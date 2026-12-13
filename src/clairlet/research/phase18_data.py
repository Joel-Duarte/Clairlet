"""Phase 18 pool partitioning, leakage verification, and evaluation protocol definitions.

Enforces strict separation across the five Phase 18 pools:
1. Training pool (`train_synthetic`, `train_natural`)
2. Training mining pool (`mining_probe` + `mining_reserve` across synthetic, natural, publisher)
3. Adaptive development pool (`squad_search`, `phase14_hotpot_search`, `phase13_search`)
4. Calibration pool (`squad_calibration`, `phase14_hotpot_calibration`, `phase13_calibration`)
5. Protected confirmation pool (`squad_confirmation` + archived `phase13_regression_confirmation`)

The 646-record canonical test remains physically sealed and is never accessed.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from clairlet.research.phase17_eval import PHASE17_SUCCESS_CRITERIA
from clairlet.research.phase17_schedules import (
    PHASE17_TYPES,
    row_key,
    sha256_file,
    summarize_pool,
    type_status,
)

PHASE18_POOL_SEED: int = 18000
PHASE18_PRIMARY_SEEDS: tuple[int, ...] = (18018, 18019)
PHASE18_BLOCK_TOKENS: int = 12000
PHASE18_NUM_BLOCKS: int = 4
PHASE18_TOTAL_TOKENS: int = PHASE18_BLOCK_TOKENS * PHASE18_NUM_BLOCKS
PHASE18_UPDATES_PER_BLOCK: int = 150
PHASE18_TOTAL_UPDATES: int = PHASE18_UPDATES_PER_BLOCK * PHASE18_NUM_BLOCKS
PHASE18_GPU_HOUR_BUDGET: float = 8.0
PHASE18_LEDGER_PATH: Path = Path("artifacts/phase18_gpu_ledger.json")

PHASE18_RUNTIME_CONTRACT: dict[str, Any] = {
    "arm": "flash-slot",
    "text_only": True,
    "date_route": "slot_iso",
    "strict_date_pattern": True,
    "duration_route": "slot_iso",
    "boolean_prompt_mode": "targeted_boolean",
    "enable_deterministic_lists": False,
    "list_cap_policy": "schema_bounded",
    "max_input_tokens": 3072,
}

PHASE18_PROTOCOL_POLICY: dict[str, Any] = {
    "version": "phase18-asat-1.0.0",
    "teacher_generated_targets_permitted": False,
    "teacher_mode": "diagnosis_selection_and_supervision_review_only",
    "teacher_rights_rationale": (
        "No external paid teacher APIs or third-party frontier-output training rights are authorized "
        "in this environment. Sub-agent T is restricted to diagnosing student failures on training-only "
        "mining pools, auditing supervision quality, and prescribing selections from already-admitted "
        "solver-verified or source-verified pools. Frontier answers are never treated as ground truth."
    ),
    "protected_typed_core_min_fraction": 0.50,
    "allowed_natural_fraction_range": [0.075, 0.50],
    "allowed_lr_range": [1e-5, 1e-4],
    "allowed_type_multiplier_range": [0.5, 3.0],
    "allowed_missing_fraction_range": [0.02, 0.15],
    "max_slot_repeats_across_blocks": 2,
    "max_admitted_mining_tokens_per_block": 3000,
    "max_targeted_replay_tokens_per_block": 2400,
    "target_accuracy_thresholds": {
        "squad_search_accepted_text": 0.65,
        "adaptive_dev_composite": 0.72,
    },
    "adaptive_dev_composite_weights": {
        "squad_search_accepted_text_accuracy": 0.50,
        "phase14_hotpot_search_all_accuracy": 0.25,
        "phase13_search_sup9_accuracy": 0.25,
    },
    "regression_tolerances": dict(PHASE17_SUCCESS_CRITERIA["regression_tolerances"]),
    "release_gates_unchanged": dict(PHASE17_SUCCESS_CRITERIA["release_gates_unchanged"]),
    "confirmation_scope_note": (
        "squad_confirmation provides genuine family-disjoint protected confirmation for natural "
        "present text extraction from untouched Phase 16 confirmation families; multi-type "
        "regression confirmation still relies on archived phase13_regression_confirmation "
        "(labeled diagnostic) because no comprehensive independent multi-type natural benchmark "
        "exists yet. Canonical 646-record test remains physically sealed."
    ),
}


def partition_synthetic_train_and_mining(
    rows: list[dict[str, Any]],
    *,
    seed: int = PHASE18_POOL_SEED,
    mining_fraction: float = 0.12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition admitted synthetic rows into slot-disjoint train and mining pools.

    Stratifies by `(field_type, effective_status, language)` so every extraction type and boolean
    polarity is represented in both pools while preserving >= 85% of small strata for training.
    """
    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (*type_status(row), str(row["language"]))
        strata[key].append(row)

    train_rows: list[dict[str, Any]] = []
    mining_rows: list[dict[str, Any]] = []
    for key in sorted(strata):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        n = len(bucket)
        if n <= 4:
            n_mine = 0
        else:
            n_mine = max(1, min(int(round(n * mining_fraction)), max(1, n // 5)))
        mining_rows.extend(bucket[:n_mine])
        train_rows.extend(bucket[n_mine:])

    train_keys = {row_key(r) for r in train_rows}
    mining_keys = {row_key(r) for r in mining_rows}
    if train_keys & mining_keys:
        raise RuntimeError("Synthetic train/mining split leaked duplicate slot keys")
    if len(train_rows) + len(mining_rows) != len(rows):
        raise RuntimeError("Synthetic train/mining split dropped rows")
    return train_rows, mining_rows


def partition_natural_train_and_mining(
    rows: list[dict[str, Any]],
    *,
    seed: int = PHASE18_POOL_SEED + 1,
    mining_family_count: int = 20,
    mining_missing_families: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition admitted natural rows into strictly family-disjoint train and mining pools."""
    rng = random.Random(seed)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family_key"])].append(row)

    missing_fams = sorted(
        fam for fam, frows in by_family.items() if any(r["expected_status"] == "missing" for r in frows)
    )
    present_only_fams = sorted(fam for fam in by_family if fam not in set(missing_fams))
    rng.shuffle(missing_fams)
    rng.shuffle(present_only_fams)

    chosen_missing = missing_fams[: min(mining_missing_families, len(missing_fams))]
    rem = max(0, mining_family_count - len(chosen_missing))
    chosen_present = present_only_fams[: min(rem, len(present_only_fams))]
    mining_fam_set = set(chosen_missing) | set(chosen_present)

    train_rows: list[dict[str, Any]] = []
    mining_rows: list[dict[str, Any]] = []
    for fam in sorted(by_family):
        if fam in mining_fam_set:
            mining_rows.extend(by_family[fam])
        else:
            train_rows.extend(by_family[fam])

    train_fams = {str(r["family_key"]) for r in train_rows}
    mining_fams = {str(r["family_key"]) for r in mining_rows}
    if train_fams & mining_fams:
        raise RuntimeError("Natural train/mining split leaked family_key overlap")
    if len(train_rows) + len(mining_rows) != len(rows):
        raise RuntimeError("Natural train/mining split dropped rows")
    return train_rows, mining_rows


def build_mining_probe_subset(
    mining_synthetic: list[dict[str, Any]],
    mining_natural: list[dict[str, Any]],
    mining_publisher: list[dict[str, Any]],
    *,
    seed: int = PHASE18_POOL_SEED + 2,
    natural_present_cap: int = 80,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the mining pool into a fast stratified probe (~240 slots) and a fresh candidate reserve.

    The probe is evaluated at each block boundary to diagnose training-only failures quickly.
    The reserve provides fresh, unseen skill-matched examples for Teacher T / Rule R admission
    without merely repeating the exact probe failure slots.
    """
    rng = random.Random(seed)
    probe: list[dict[str, Any]] = []
    reserve: list[dict[str, Any]] = []

    # Synthetic probe: stratified sample across all 9 types + boolean polarities (~140 slots)
    syn_by_ts: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in mining_synthetic:
        syn_by_ts[type_status(row)].append(row)

    per_stratum_cap: dict[tuple[str, str], int] = {
        ("text", "present"): 18,
        ("text", "missing"): 8,
        ("date", "present"): 20,
        ("list", "present"): 20,
        ("duration", "present"): 16,
        ("boolean", "true"): 10,
        ("boolean", "false"): 10,
        ("boolean", "missing"): 4,
        ("object", "present"): 14,
        ("number", "present"): 12,
        ("number", "missing"): 4,
        ("enum", "present"): 8,
        ("enum", "missing"): 6,
        ("time", "present"): 12,
    }
    for key in sorted(syn_by_ts):
        bucket = list(syn_by_ts[key])
        rng.shuffle(bucket)
        take = min(per_stratum_cap.get(key, 8), max(1, len(bucket) // 2))
        if len(bucket) == 1:
            take = 1
        probe.extend(bucket[:take])
        reserve.extend(bucket[take:])

    # Natural probe: all mining missing rows + stratified present rows across mining families
    nat_missing = [r for r in mining_natural if r["expected_status"] == "missing"]
    nat_present = [r for r in mining_natural if r["expected_status"] == "present"]
    probe.extend(nat_missing)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in nat_present:
        by_fam[str(row["family_key"])].append(row)
    fam_order = sorted(by_fam)
    rng.shuffle(fam_order)
    per_fam = max(1, natural_present_cap // max(1, len(fam_order)))
    nat_probe_selected: list[dict[str, Any]] = []
    nat_leftovers: list[dict[str, Any]] = []
    for fam in fam_order:
        bucket = list(by_fam[fam])
        rng.shuffle(bucket)
        nat_probe_selected.extend(bucket[:per_fam])
        nat_leftovers.extend(bucket[per_fam:])
    if len(nat_probe_selected) < natural_present_cap and nat_leftovers:
        rng.shuffle(nat_leftovers)
        need = natural_present_cap - len(nat_probe_selected)
        nat_probe_selected.extend(nat_leftovers[:need])
        nat_leftovers = nat_leftovers[need:]
    probe.extend(nat_probe_selected[:natural_present_cap])
    reserve.extend(nat_probe_selected[natural_present_cap:])
    reserve.extend(nat_leftovers)

    # Publisher-grounded natural-typed slots: put all 17 in probe (tagged publisher_grounded)
    # and keep them clearly tagged so Teacher T can inspect real natural-typed failures/skills.
    probe.extend(mining_publisher)

    probe_keys = {row_key(r) for r in probe}
    reserve_keys = {row_key(r) for r in reserve}
    if probe_keys & reserve_keys:
        raise RuntimeError("Mining probe and reserve overlap")
    # Ensure every extraction type is present in the probe
    probe_types = {str(r["field_type"]) for r in probe}
    missing_types = set(PHASE17_TYPES) - probe_types
    if missing_types:
        raise RuntimeError(f"Mining probe missing extraction types: {sorted(missing_types)}")
    return probe, reserve


def verify_pool_disjointness(
    *,
    train_synthetic: list[dict[str, Any]],
    train_natural: list[dict[str, Any]],
    mining_probe: list[dict[str, Any]],
    mining_reserve: list[dict[str, Any]],
    eval_family_sets: dict[str, set[str]],
) -> dict[str, Any]:
    """Verify strict slot-key and natural-family separation across all Phase 18 pools."""
    train_syn_keys = {row_key(r) for r in train_synthetic}
    train_nat_keys = {row_key(r) for r in train_natural}
    probe_keys = {row_key(r) for r in mining_probe}
    reserve_keys = {row_key(r) for r in mining_reserve}

    slot_overlaps = {
        "train_syn__mining_probe": len(train_syn_keys & probe_keys),
        "train_syn__mining_reserve": len(train_syn_keys & reserve_keys),
        "train_nat__mining_probe": len(train_nat_keys & probe_keys),
        "train_nat__mining_reserve": len(train_nat_keys & reserve_keys),
        "mining_probe__mining_reserve": len(probe_keys & reserve_keys),
    }

    train_nat_fams = {str(r["family_key"]) for r in train_natural}
    mining_nat_fams = {
        str(r["family_key"])
        for r in (mining_probe + mining_reserve)
        if r.get("source_dataset") == "rajpurkar/squad_v2"
    }
    family_overlaps: dict[str, int] = {
        "train_nat__mining_nat": len(train_nat_fams & mining_nat_fams),
    }
    for cohort_name, fams in sorted(eval_family_sets.items()):
        family_overlaps[f"train_nat__{cohort_name}"] = len(train_nat_fams & fams)
        family_overlaps[f"mining_nat__{cohort_name}"] = len(mining_nat_fams & fams)

    # Pairwise disjointness across SQuAD eval splits (search, calibration, confirmation)
    squad_cohorts = [c for c in sorted(eval_family_sets) if c.startswith("squad_")]
    for i, left in enumerate(squad_cohorts):
        for right in squad_cohorts[i + 1 :]:
            family_overlaps[f"{left}__{right}"] = len(eval_family_sets[left] & eval_family_sets[right])

    total_leaks = sum(slot_overlaps.values()) + sum(family_overlaps.values())
    if total_leaks != 0:
        raise RuntimeError(
            f"Phase 18 pool isolation check failed: slot_overlaps={slot_overlaps}, "
            f"family_overlaps={family_overlaps}"
        )
    return {
        "passed": True,
        "slot_overlaps": slot_overlaps,
        "family_overlaps": family_overlaps,
    }


def write_pool_jsonl(root: Path, path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Write a slot JSONL pool and return its manifest summary with SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "file": str(path.relative_to(root)),
        "sha256": sha256_file(path),
        **summarize_pool(rows),
    }


def summarize_eval_cohort_records(records: list[Any], path: Path, root: Path, role: str) -> dict[str, Any]:
    """Summarize a CanonicalRecord evaluation cohort for the locked Phase 18 eval protocol."""
    by_type: Counter[str] = Counter()
    by_type_status: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    families: set[str] = set()
    cf_groups: set[str] = set()
    for rec in records:
        if rec.split.value == "test":
            raise RuntimeError(f"Refusing sealed canonical test record in {path}")
        sources[rec.source_dataset] += 1
        prov_group = rec.provenance.get("phase16_split_group")
        fam = prov_group.strip() if isinstance(prov_group, str) and prov_group.strip() else (rec.split_group_id or rec.schema_family)
        families.add(fam)
        if rec.provenance.get("cf_group"):
            cf_groups.add(str(rec.provenance["cf_group"]))
        labels = rec.effective_labels()
        for fname, spec in rec.fields.items():
            if fname not in labels:
                continue
            lbl = labels[fname]
            kind = spec.type.value
            by_type[kind] += 1
            st = lbl.status.value
            if kind == "boolean" and st == "present":
                st = f"present_{str(lbl.value).lower()}"
            by_type_status[f"{kind}/{st}"] += 1
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256_file(path),
        "role": role,
        "documents": len(records),
        "fields": sum(by_type.values()),
        "families": len(families),
        "counterfactual_groups": len(cf_groups),
        "sources": dict(sorted(sources.items())),
        "by_type": dict(sorted(by_type.items())),
        "by_type_status": dict(sorted(by_type_status.items())),
    }
