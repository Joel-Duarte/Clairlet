"""Freeze Phase 27 synthetic cohort membership and execution contracts from metadata only.

This command never decodes Phase19 source text/labels or Phase25 prediction values.
It records exact cohort hashes and candidate/runtime hashes, but leaves the rows
file hash unset until a separate authorized materializer creates Phase27 rows.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sqlite3
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from phase26_freeze_natural_eval import (  # noqa: E402
    IDENTITY_KEYS,
    _metadata_object,
    _row_membership_digest,
)
from phase26_score_dev import prompt_contract as phase26_prompt_contract  # noqa: E402
from phase27_eval_contract import CONTRACT, contract_dict, validate_contract  # noqa: E402

from clairlet.runtime.flash import FlashExtractor  # noqa: E402

LOCK_SCHEMA = "phase27-synthetic-metadata-lock-v1"
LOCK_DOMAIN = b"clairlet-phase27-synthetic-metadata-lock-v1\0"
P19_MANIFEST = ROOT / "artifacts/phase19_eval_manifest.json"
P19_SYNTHETIC_ROWS = ROOT / "data/phase19/eval/synthetic_unseen_family_eval.jsonl"
P19_NATURAL_ROWS = ROOT / "data/phase19/eval/fresh_natural_eval.jsonl"
P25_MANIFEST = ROOT / "artifacts/phase25_eval_manifest.json"
P25_TRAIN_ROOT = ROOT / "data/phase25/train"
P25_PREDICTIONS = ROOT / "data/phase25/predictions"
P21_EXCLUSIONS = ROOT / "artifacts/phase21_cache/phase21_eval_exclusions.json"
P22_EXCLUSIONS = ROOT / "artifacts/phase22_cache/phase22_eval_exclusions.json"
REGISTRY = ROOT / "data/phase19/reservoir/registry.sqlite"
P26_MASTER = ROOT / "artifacts/phase26_natural_eval_manifest.json"
P26_DEV = ROOT / "artifacts/phase26_natural_dev_manifest.json"
P26_CONFIRMATION = ROOT / "artifacts/phase26_natural_confirmation_manifest.json"
P26_MATERIALIZATION = ROOT / "artifacts/phase26_dev_materialization_manifest.json"
P26_SCORER = ROOT / "scripts/phase26_score_dev.py"
P26_FREEZER = ROOT / "scripts/phase26_freeze_natural_eval.py"
P27_SCORER = ROOT / "scripts/phase27_score_dev.py"
P27_MATERIALIZER = ROOT / "scripts/phase27_materialize_dev.py"
P27_LOCKER = ROOT / "scripts/phase27_metadata_lock.py"
P27_TRAINER = ROOT / "scripts/phase27_qwen4b_train.py"
BASELINE_LOCK = ROOT / "artifacts/phase27_synthetic_dev_lock_baseline.json"
QWEN4B_REVISION_SOURCE = ROOT / "docs/research/PHASE26_QWEN_CHECKPOINT_VERIFICATION.md"
OUTPUT_LOCK = ROOT / "artifacts/phase27_synthetic_dev_lock.json"

PHASE26_PARTITION_SEED = "phase26-natural-family-split-20261203-v1"
P26_CHECKPOINTS = {
    "phase26_minicpm5_2b_seed2502_72k": {
        "checkpoint": ROOT
        / "artifacts/phase26_training_matched_continue/minicpm5_2b_seed2502_to72000/step_01390_tokens_0063064/checkpoint.json",
        "adapter": ROOT
        / "artifacts/phase26_training_matched_continue/minicpm5_2b_seed2502_to72000/step_01390_tokens_0063064/adapter",
        "adapter_weight_name": "adapter_model.safetensors",
        "expected_model_id": "openbmb/MiniCPM5-2B-Base",
        "expected_revision": "e09861095569642c3cf632d80e3200ee1d30b547",
    },
    "phase26_qwen35_08b_seed2502_72k": {
        "checkpoint": ROOT
        / "artifacts/phase26_training_matched_continue/qwen35_08b_seed2502_to72000/step_01390_tokens_0072013/checkpoint.json",
        "adapter": ROOT
        / "artifacts/phase26_training_matched_continue/qwen35_08b_seed2502_to72000/step_01390_tokens_0072013/adapter",
        "adapter_weight_name": "adapter_model.safetensors",
        "expected_model_id": "Qwen/Qwen3.5-0.8B-Base",
        "expected_revision": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_directory(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(current for current in path.rglob("*") if current.is_file()):
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(item)))
    return digest.hexdigest()


def sha256_python_tree(path: Path) -> str:
    """Hash Python source files only, excluding bytecode and runtime caches."""
    digest = hashlib.sha256()
    files = sorted(
        current for current in path.rglob("*.py")
        if current.is_file() and "__pycache__" not in current.parts
    )
    for item in files:
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(item)))
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def digest_sorted(values: set[str] | list[str]) -> str:
    return canonical_sha(sorted(str(value) for value in values))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required metadata file missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Metadata manifest must be an object: {path}")
    return value


def read_allowlisted_rows(path: Path, keys: set[str]) -> list[dict[str, Any]]:
    """Project only named top-level JSON properties; skip all other values."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = _metadata_object(line, keys)
            if not isinstance(row, dict):
                raise ValueError(f"Metadata row {line_number} is not an object")
            rows.append(row)
    return rows


def family_selection(
    source_rows: list[dict[str, Any]],
    excluded_families: set[str],
    conflict_families: set[str] | None = None,
) -> set[str]:
    """Select every complete source family left after frozen exclusions."""
    conflict_families = conflict_families or set()
    families = {str(row["family_key"]) for row in source_rows if row.get("family_key")}
    selected = families - excluded_families - conflict_families
    expected = CONTRACT.selected_family_count
    if len(families) != CONTRACT.source_family_count:
        raise ValueError("Phase19 synthetic family count differs from the frozen contract")
    if len(selected) != expected:
        raise ValueError("Available complete synthetic family count differs from the frozen contract")
    return selected


def _phase21_22_conflicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    conflicts: dict[str, set[str]] = {key: set() for key in {str(r["family_key"]) for r in rows}}
    reports: dict[str, Any] = {}
    for path in (P21_EXCLUSIONS, P22_EXCLUSIONS):
        manifest = _read_json(path)
        family_ids = {str(value) for value in manifest.get("family_keys", [])}
        document_ids = {str(value) for value in manifest.get("document_ids", [])}
        source_ids = {str(value) for value in manifest.get("source_record_ids", [])}
        source_hashes = {str(value) for value in manifest.get("source_record_sha256", [])}
        for row in rows:
            family = str(row["family_key"])
            if family in family_ids or str(row.get("document_id", "")) in document_ids:
                conflicts[family].add(path.name)
            source_id = str(row.get("source_record_id", ""))
            if source_id and (source_id in source_ids or _source_record_fingerprint(row) in source_hashes):
                conflicts[family].add(path.name)
        reports[path.name] = {
            "manifest_sha256": sha256_file(path),
            "candidate_family_overlap": sum(bool(conflicts[family]) for family in conflicts),
            "candidate_document_overlap": len(
                {str(row["document_id"]) for row in rows} & document_ids
            ),
            "candidate_source_record_overlap": len(
                {str(row["source_record_id"]) for row in rows if row.get("source_record_id")}
                & source_ids
            ),
            "normalized_text_hash_overlap": "not_checked; text was not read",
        }
    return {"conflicts": conflicts, "reports": reports}


def _source_record_fingerprint(row: dict[str, Any]) -> str:
    source = str(row.get("source_dataset") or "")
    source_id = str(row.get("source_record_id") or "")
    return hashlib.sha256(f"{source}\x1f{source_id}".encode("utf-8")).hexdigest()


def _phase25_prediction_identity_audit(
    candidate_rows: list[dict[str, Any]], candidate_families: set[str]
) -> dict[str, Any]:
    candidates = {
        key: {str(row[key]) for row in candidate_rows if row.get(key) is not None}
        for key in (*IDENTITY_KEYS, "field_name")
    }
    cohort_files: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cohort_pairs: dict[str, list[set[tuple[str, str]]]] = defaultdict(list)
    all_request_ids: set[str] = set()
    all_document_ids: set[str] = set()
    file_count = 0
    for path in sorted(P25_PREDICTIONS.rglob("*.jsonl")):
        rel = path.relative_to(P25_PREDICTIONS)
        cohort = "/".join(rel.parts[-2:])
        rows = read_allowlisted_rows(path, {"request_id", "document_id"})
        pairs = {
            (str(row["request_id"]), str(row["document_id"]))
            for row in rows
            if row.get("request_id") is not None and row.get("document_id") is not None
        }
        missing = sum(
            row.get("request_id") is None or row.get("document_id") is None for row in rows
        )
        cohort_pairs[cohort].append(pairs)
        cohort_files[cohort].append(
            {
                "file_sha256": sha256_file(path),
                "identity_pairs": len(pairs),
                "identity_pairs_sha256": canonical_sha([list(pair) for pair in sorted(pairs)]),
                "rows_missing_one_or_both_allowed_identity_keys": missing,
            }
        )
        all_request_ids.update(request for request, _ in pairs)
        all_document_ids.update(document for _, document in pairs)
        file_count += 1

    conn = sqlite3.connect(f"file:{REGISTRY}?mode=ro", uri=True)
    registry_rows: set[tuple[str, str, str, str, str]] = set()
    for column, values in (("record_id", sorted(all_request_ids)), ("document_id", sorted(all_document_ids))):
        for start in range(0, len(values), 200):
            batch = values[start : start + 200]
            if not batch:
                continue
            placeholders = ",".join("?" for _ in batch)
            query = (
                "SELECT record_id,document_id,source_record_id,family_key,counterfactual_group "
                f"FROM slots WHERE {column} IN ({placeholders})"
            )
            for row in conn.execute(query, batch):
                registry_rows.add(tuple("" if value is None else str(value) for value in row))
    conn.close()

    registry_candidate_conflicts = {
        "family_key": len({row[3] for row in registry_rows if row[3] in candidate_families}),
        "source_record_id": len(
            {row[2] for row in registry_rows if row[2] in candidates["source_record_id"]}
        ),
        "counterfactual_group": len(
            {row[4] for row in registry_rows if row[4] and row[4] in candidates["counterfactual_group"]}
        ),
    }
    direct_conflicts = {
        "request_id_to_record_id": len(all_request_ids & candidates["record_id"]),
        "document_id_to_document_id": len(all_document_ids & candidates["document_id"]),
        "request_id_to_source_record_id": len(all_request_ids & candidates["source_record_id"]),
        "request_id_to_counterfactual_group": len(
            all_request_ids & candidates["counterfactual_group"]
        ),
    }
    cohort_summary = {}
    for cohort, pairs_by_file in sorted(cohort_pairs.items()):
        signature_count = len({frozenset(pairs) for pairs in pairs_by_file})
        pair_union = set().union(*pairs_by_file) if pairs_by_file else set()
        missing = sum(
            item["rows_missing_one_or_both_allowed_identity_keys"]
            for item in cohort_files[cohort]
        )
        cohort_summary[cohort] = {
            "files": len(pairs_by_file),
            "identity_signatures": signature_count,
            "unique_identity_pairs": len(pair_union),
            "identity_pairs_sha256": canonical_sha([list(pair) for pair in sorted(pair_union)]),
            "rows_missing_one_or_both_allowed_identity_keys": missing,
            "fully_auditable_by_allowed_keys": missing == 0 and signature_count == 1,
            "files_metadata": cohort_files[cohort],
        }
    return {
        "projection": "request_id and document_id only; all other prediction JSON properties skipped",
        "prediction_values_decoded": False,
        "files_projected": file_count,
        "cohorts": cohort_summary,
        "registry": {
            "database_path": "data/phase19/reservoir/registry.sqlite",
            "query_columns": [
                "record_id", "document_id", "source_record_id", "family_key", "counterfactual_group"
            ],
            "exact_request_ids_resolved": len({row[0] for row in registry_rows} & all_request_ids),
            "unique_request_ids": len(all_request_ids),
            "exact_document_ids_resolved": len({row[1] for row in registry_rows} & all_document_ids),
            "unique_document_ids": len(all_document_ids),
            "matched_allowlisted_rows_sha256": canonical_sha([list(row) for row in sorted(registry_rows)]),
            "candidate_conflicts": registry_candidate_conflicts,
        },
        "direct_identity_conflicts": direct_conflicts,
        "screen_natural_membership_available": False,
        "screen_natural_identity_gap": (
            "Phase25 screen_natural prediction rows do not expose request_id/document_id; "
            "the aggregate screen manifest has no member identity digest."
        ),
    }


def _phase26_natural_identity_audit(candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    p19 = _read_json(P19_MANIFEST)
    master = _read_json(P26_MASTER)
    dev = _read_json(P26_DEV)
    confirmation = _read_json(P26_CONFIRMATION)
    natural_rows = read_allowlisted_rows(P19_NATURAL_ROWS, set(IDENTITY_KEYS) | {"field_name"})
    families = {str(row["family_key"]) for row in natural_rows}
    ranked = sorted(
        families,
        key=lambda family: (
            hashlib.sha256(f"{PHASE26_PARTITION_SEED}\0{family}".encode()).hexdigest(),
            family,
        ),
    )
    assignments = {
        "fresh_natural_dev": set(ranked[:300]),
        "fresh_natural_confirmation": set(ranked[300:600]),
        "unassigned_reserve": set(ranked[600:]),
    }
    partition_manifest = p19["partitions"]["fresh_natural_eval"]
    source_decl = master["phase19_source"]
    if len(natural_rows) != int(partition_manifest["rows"]):
        raise ValueError("Phase26 natural identity row count differs from Phase19 metadata")
    if source_decl.get("declared_sha256") != partition_manifest.get("sha256"):
        raise ValueError("Phase26 master does not bind the Phase19 natural source hash")
    if master.get("canonical_test_accessed") is not False:
        raise ValueError("Phase26 master does not attest canonical-test isolation")
    if master.get("phase25_protected_research_accessed") is not False:
        raise ValueError("Phase26 master does not attest protected Phase25 isolation")
    for name, manifest in (("fresh_natural_dev", dev), ("fresh_natural_confirmation", confirmation)):
        declared = manifest.get("membership", {})
        selected = [row for row in natural_rows if str(row["family_key"]) in assignments[name]]
        if len(assignments[name]) != int(declared.get("families", -1)):
            raise ValueError(f"Phase26 {name} family count does not verify")
        family_hash = canonical_sha(sorted(assignments[name]))
        if family_hash != declared.get("family_membership_sha256"):
            raise ValueError(f"Phase26 {name} family membership digest does not verify")
        if _row_membership_digest(selected) != declared.get("row_membership_sha256"):
            raise ValueError(f"Phase26 {name} row identity digest does not verify")
    for name, assigned in assignments.items():
        declared = master["partitions"][name]
        if len(assigned) != int(declared.get("families", -1)):
            raise ValueError(f"Phase26 {name} master family count does not verify")
        if canonical_sha(sorted(assigned)) != declared.get("family_membership_sha256"):
            raise ValueError(f"Phase26 {name} master family digest does not verify")
    candidate_identity = {
        key: {str(row[key]) for row in candidate_rows if row.get(key) is not None}
        for key in IDENTITY_KEYS
    }
    natural_identity = {
        key: {str(row[key]) for row in natural_rows if row.get(key) is not None}
        for key in IDENTITY_KEYS
    }
    overlaps = {key: len(candidate_identity[key] & natural_identity[key]) for key in IDENTITY_KEYS}
    return {
        "phase26_protected_payloads_read": False,
        "phase26_partition_memberships_verified_from_phase19_identity_metadata": True,
        "phase26_partitions": {
            name: {
                "families": len(keys),
                "family_membership_sha256": canonical_sha(sorted(keys)),
            }
            for name, keys in assignments.items()
        },
        "candidate_identity_overlap_with_phase19_natural_source": overlaps,
        "phase26_master_sha256": sha256_file(P26_MASTER),
        "phase26_dev_manifest_sha256": sha256_file(P26_DEV),
        "phase26_confirmation_manifest_sha256": sha256_file(P26_CONFIRMATION),
        "phase19_natural_manifest_declares_zero_train_overlap": (
            p19.get("disjointness_checks", {}).get("train_vs_fresh_natural_eval_family_overlap") == 0
        ),
        "scope": "Phase26 memberships are natural-only; protected confirmation/reserve payloads were not read.",
    }


def _phase25_training_identity_audit(candidate_families: set[str], candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    conflicts = {key: set() for key in IDENTITY_KEYS}
    row_counts: dict[str, int] = {}
    for path in sorted(P25_TRAIN_ROOT.glob("seed_*.jsonl")):
        rows = read_allowlisted_rows(path, set(IDENTITY_KEYS) | {"field_name"})
        row_counts[path.name] = len(rows)
        for key in IDENTITY_KEYS:
            candidate_values = {
                str(row[key]) for row in candidate_rows if row.get(key) is not None
            }
            train_values = {str(row[key]) for row in rows if row.get(key) is not None}
            conflicts[key].update(candidate_values & train_values)
    p19 = _read_json(P19_MANIFEST)
    declared = p19.get("disjointness_checks", {}).get("train_vs_unseen_family_eval_overlap")
    return {
        "phase19_train_family_overlap_declared": declared,
        "phase25_sampled_training_identity_files": row_counts,
        "candidate_overlap_by_identity_key": {key: len(values) for key, values in conflicts.items()},
        "scope_note": "Observed Phase25 seed files plus Phase19 declared full train-pool family exclusion; no training labels were decoded.",
    }


def _checkpoint_metadata() -> dict[str, Any]:
    result = {}
    for candidate_key, declaration in P26_CHECKPOINTS.items():
        checkpoint_path = declaration["checkpoint"]
        adapter_path = declaration["adapter"]
        checkpoint = _read_json(checkpoint_path)
        weight_path = adapter_path / declaration["adapter_weight_name"]
        if not weight_path.is_file():
            raise FileNotFoundError(f"Phase26 adapter weight is missing for {candidate_key}")
        if checkpoint.get("model_id") != declaration["expected_model_id"]:
            raise ValueError(f"Unexpected Phase26 base model for {candidate_key}")
        if checkpoint.get("revision") != declaration["expected_revision"]:
            raise ValueError(f"Unexpected Phase26 base revision for {candidate_key}")
        if checkpoint.get("seed") != 2502 or checkpoint.get("canonical_test_accessed") is not False:
            raise ValueError(f"Phase26 checkpoint metadata is not the expected protected-safe seed for {candidate_key}")
        result[candidate_key] = {
            "model_id": checkpoint["model_id"],
            "base_revision": checkpoint["revision"],
            "revision": checkpoint["revision"],
            "seed": checkpoint["seed"],
            "checkpoint_step": checkpoint["checkpoint_step"],
            "requested_reference_tokens": checkpoint["requested_token_milestone"],
            "actual_cumulative_supervised_tokens": checkpoint["cumulative_supervised_tokens"],
            "checkpoint_metadata_path": checkpoint_path.relative_to(ROOT).as_posix(),
            "checkpoint_metadata_sha256": sha256_file(checkpoint_path),
            "checkpoint_type": "trained",
            "loader": "qwen" if candidate_key.startswith("phase26_qwen") else "hf",
            "adapter_path": adapter_path.relative_to(ROOT).as_posix(),
            "adapter_tree_sha256": sha256_directory(adapter_path),
            "adapter_weight_file": weight_path.relative_to(ROOT).as_posix(),
            "adapter_weight_sha256": sha256_file(weight_path),
            "parent_adapter_sha256": checkpoint.get("parent_adapter_sha256"),
            "training_exposure_identity_sha256": checkpoint.get("training_exposure_identity_sha256"),
            "continuation_exposure_identity_sha256": checkpoint.get("continuation_exposure_identity_sha256"),
        }
    return result


def _runtime_contract_hashes() -> dict[str, Any]:
    p26_materialization = _read_json(P26_MATERIALIZATION)
    frozen_prompt = p26_materialization.get("prompt_contract")
    active_prompt = phase26_prompt_contract()
    if not isinstance(frozen_prompt, dict) or not isinstance(active_prompt, dict):
        raise ValueError("Verified and active Phase26 prompt contracts must be objects")
    differences = sorted(
        key for key in set(frozen_prompt) | set(active_prompt)
        if frozen_prompt.get(key) != active_prompt.get(key)
    )
    flash_path = ROOT / "src/clairlet/runtime/flash.py"
    observed_flash_sha256 = sha256_file(flash_path)
    if differences:
        ast_only_difference = (
            differences == ["renderer_function_ast_sha256"]
            and frozen_prompt.get("runtime_flash_sha256") == active_prompt.get("runtime_flash_sha256")
            and active_prompt.get("runtime_flash_sha256") == observed_flash_sha256
        )
        if not ast_only_difference:
            raise ValueError(
                "Active Phase26 renderer/prompt differs from the verified materialization contract; "
                f"mismatched keys: {', '.join(differences)}"
            )
    scoring = p26_materialization.get("scoring_contract", {})
    scorer_hash = sha256_file(P26_SCORER)
    if scoring.get("implementation_sha256") != scorer_hash:
        raise ValueError("Phase26 scorer hash differs from its verified materialization manifest")
    decode_source = textwrap.dedent(inspect.getsource(FlashExtractor.generate))
    decode_contract = {
        "method": "FlashExtractor.generate; incremental grammar-constrained greedy argmax",
        "selection": "scores.argmax(-1)",
        "sampling": False,
        "temperature": None,
        "top_p": None,
        "beam_search": False,
        "token_cap": "schema bounded through list_cap_policy=schema_bounded",
        "eos_handling": "stop on tokenizer EOS or completed constrained object",
        "generation_method_source_sha256": hashlib.sha256(decode_source.encode("utf-8")).hexdigest(),
    }
    if not P27_SCORER.is_file() or not P27_MATERIALIZER.is_file() or not P27_TRAINER.is_file():
        raise FileNotFoundError("Phase27 materializer, scorer, and trainer must exist before runtime lock")
    return {
        "phase26_verified_prompt_contract": frozen_prompt,
        "prompt_contract_sha256": canonical_sha(frozen_prompt),
        "renderer_function_ast_sha256": frozen_prompt["renderer_function_ast_sha256"],
        "system_preamble_sha256": frozen_prompt["system_preamble_sha256"],
        "runtime_flash_sha256": frozen_prompt["runtime_flash_sha256"],
        "phase26_scorer_sha256": scorer_hash,
        "phase26_freezer_sha256": sha256_file(P26_FREEZER),
        "phase26_materialization_manifest_sha256": sha256_file(P26_MATERIALIZATION),
        "phase27_scorer_sha256": sha256_file(P27_SCORER),
        "phase27_materializer_sha256": sha256_file(P27_MATERIALIZER),
        "phase27_metadata_lock_script_sha256": sha256_file(P27_LOCKER),
        "phase27_contract_script_sha256": sha256_file(ROOT / "scripts/phase27_eval_contract.py"),
        "clairlet_source_tree_sha256": sha256_python_tree(ROOT / "src/clairlet"),
        "phase27_training_script_sha256": sha256_file(P27_TRAINER),
        "decode_contract": decode_contract,
        "decode_contract_sha256": canonical_sha(decode_contract),
    }


def _lock_digest(lock: dict[str, Any]) -> str:
    core = {key: value for key, value in lock.items() if key != "lock_sha256"}
    payload = json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(LOCK_DOMAIN + payload.encode("utf-8")).hexdigest()


def build_lock() -> dict[str, Any]:
    """Build a membership and runtime lock without reading answer-bearing payloads."""
    validate_contract()
    p19 = _read_json(P19_MANIFEST)
    p25 = _read_json(P25_MANIFEST)
    p19_partition = p19["partitions"]["synthetic_unseen_family_eval"]
    source_rows = read_allowlisted_rows(
        P19_SYNTHETIC_ROWS,
        set(IDENTITY_KEYS) | {"field_name", "field_type", "language", "source_dataset"},
    )
    required = set(IDENTITY_KEYS) | {"field_name", "field_type", "language", "source_dataset"}
    if any(not required <= set(row) for row in source_rows):
        raise ValueError("Phase19 synthetic inventory lacks required metadata identity/coverage fields")
    actual_source_sha256 = sha256_file(P19_SYNTHETIC_ROWS)
    if actual_source_sha256 != p19_partition["sha256"]:
        raise ValueError("Phase19 synthetic source inventory hash differs from its manifest")
    if len(source_rows) != int(p19_partition["rows"]):
        raise ValueError("Phase19 synthetic inventory row count differs from its metadata manifest")
    family_ids = {str(row["family_key"]) for row in source_rows}
    if len(family_ids) != int(p19_partition["unique_families"]):
        raise ValueError("Phase19 synthetic family count differs from its metadata manifest")
    p25_synthetic_source_hash = p25.get("forge_source_hashes", {}).get("unseen_family_eval_sha256")
    allocated = {
        str(family)
        for entries in p25.get("synthetic_family_allocation", {}).values()
        for family in entries
    }
    if len(allocated) != CONTRACT.excluded_phase25_families or not allocated <= family_ids:
        raise ValueError("Phase25 explicit synthetic family allocation differs from the frozen exclusion set")
    conflict_audit = _phase21_22_conflicts(source_rows)
    conflict_families = {
        family for family, sources in conflict_audit["conflicts"].items() if sources
    }
    if conflict_families:
        raise ValueError("Phase19 synthetic families overlap published Phase21/22 identities")
    selected_families = family_selection(source_rows, allocated, conflict_families)
    selected_rows = [row for row in source_rows if str(row["family_key"]) in selected_families]
    if len(selected_rows) != 6140:
        raise ValueError("Phase27 selected row denominator differs from the audited 30-family cohort")

    # Metadata-only direct identity and registry mapping for prior Phase25 outputs.
    p25_audit = _phase25_prediction_identity_audit(selected_rows, selected_families)
    if any(p25_audit["direct_identity_conflicts"].values()):
        raise ValueError("Phase25 prediction identities overlap the selected Phase27 synthetic cohort")
    if any(p25_audit["registry"]["candidate_conflicts"].values()):
        raise ValueError("Phase25 registry-mapped family/source identities overlap the Phase27 cohort")

    # Phase25 training metadata and Phase26 natural family/identity partitions.
    train_audit = _phase25_training_identity_audit(selected_families, selected_rows)
    if train_audit["phase19_train_family_overlap_declared"] != 0:
        raise ValueError("Phase19 manifest does not declare zero train/synthetic-family overlap")
    if any(train_audit["candidate_overlap_by_identity_key"].values()):
        raise ValueError("Observed Phase25 training identities overlap the Phase27 cohort")
    p26_audit = _phase26_natural_identity_audit(selected_rows)
    if any(p26_audit["candidate_identity_overlap_with_phase19_natural_source"].values()):
        raise ValueError("Phase27 synthetic identities overlap a Phase26 natural partition source")

    field_types = Counter(str(row["field_type"]) for row in selected_rows)
    languages = Counter(str(row["language"]) for row in selected_rows)
    sources = Counter(str(row["source_dataset"]) for row in selected_rows)
    documents = {str(row["document_id"]) for row in selected_rows}
    contract_payload = contract_dict()
    qwen4b_revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    verification_doc = QWEN4B_REVISION_SOURCE.read_text(encoding="utf-8")
    if "[Qwen/Qwen3.5-4B]" not in verification_doc or qwen4b_revision not in verification_doc:
        raise ValueError("Pinned Qwen3.5-4B Instruct revision is not present in the verification record")

    lock: dict[str, Any] = {
        "schema_version": LOCK_SCHEMA,
        "status": "membership_and_protocol_frozen_rows_hash_pending",
        "scoring_ready": False,
        "cohort": "phase27_synthetic_dev_exploratory",
        "scope": "synthetic-only pilot; natural results absent; no complete all-history disjointness claim",
        "contract": contract_payload,
        "contract_sha256": canonical_sha(contract_payload),
        "source": {
            "path": P19_SYNTHETIC_ROWS.relative_to(ROOT).as_posix(),
            "manifest_path": P19_MANIFEST.relative_to(ROOT).as_posix(),
            "phase19_manifest_sha256": sha256_file(P19_MANIFEST),
            "phase19_declared_source_sha256": p19_partition["sha256"],
            "phase19_observed_source_file_sha256": actual_source_sha256,
            "phase25_declared_unseen_source_sha256": p25_synthetic_source_hash,
            "phase25_source_bytes_match_current_phase19": p25_synthetic_source_hash == p19_partition["sha256"],
            "phase25_source_note": "Phase25 content hash differs; exclusions rely on exact explicit family allocations, not a byte-identical source claim.",
            "source_rows_metadata_projected": len(source_rows),
            "source_families": len(family_ids),
            "source_text_or_labels_decoded": False,
            "source_identity_keys": sorted(IDENTITY_KEYS),
        },
        "membership": {
            "selection_unit": "complete family_key bundle",
            "selection_rule": "all Phase19 synthetic unseen-family bundles after explicit prior-audit exclusions",
            "families": len(selected_families),
            "documents": len(documents),
            "field_rows": len(selected_rows),
            "family_membership_sha256": digest_sorted(selected_families),
            "row_membership_sha256": _row_membership_digest(selected_rows),
            "field_type_counts": dict(sorted(field_types.items())),
            "language_counts": dict(sorted(languages.items())),
            "source_counts": dict(sorted(sources.items())),
            "phase25_allocated_family_count_excluded": len(allocated),
            "family_ids_or_row_ids_emitted": False,
        },
        "disjointness_audits": {
            "phase19_declared_training_family_overlap": 0,
            "phase25_training": train_audit,
            "phase21_22_published_identity_exclusions": conflict_audit["reports"],
            "phase25_prediction_identity_projection": p25_audit,
            "phase26_natural_partition_identity_audit": p26_audit,
            "phase25_screen_natural_identity_membership_available": False,
            "complete_all_history_disjointness_claim": False,
        },
        "protected_data": {
            "phase25_prediction_values_decoded": False,
            "phase25_screen_natural_prediction_values_decoded": False,
            "phase26_confirmation_payload_read": False,
            "phase26_reserve_payload_read": False,
            "canonical_test_accessed": False,
            "phase25_research_raw_labels_or_scores_read": False,
        },
        "models": {
            "qwen35_4b_instruct_unadapted": {
                "model_id": "Qwen/Qwen3.5-4B",
                "revision": qwen4b_revision,
                "checkpoint_type": "instruction_tuned",
                "loader": "qwen",
                "revision_source_sha256": sha256_file(QWEN4B_REVISION_SOURCE),
                "adapter_path": None,
            },
            **_checkpoint_metadata(),
        },
        "runtime_contract_hashes": _runtime_contract_hashes(),
        "rows_binding": {
            "phase27_rows_path": "data/phase27/synthetic_dev.jsonl",
            "phase27_rows_sha256": None,
            "status": "pending authorized materialization and exact row hash",
            "scorer_must_verify_hash_before_decoding_rows": True,
        },
    }
    lock["lock_sha256"] = _lock_digest(lock)
    return lock



def _checkpoint_hash_manifest_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_qwen4b_milestone_checkpoint(checkpoint_dir: Path, milestone: int) -> dict[str, Any]:
    """Verify a Phase27 Qwen4B checkpoint and bind its complete artifact hashes."""
    allowed = set(CONTRACT.token_milestones)
    if milestone not in allowed:
        raise ValueError("checkpoint milestone is not in the frozen Phase27 contract")
    metadata_path = checkpoint_dir / "checkpoint.json"
    hash_manifest_path = checkpoint_dir / "hash_manifest.json"
    if not metadata_path.is_file() or not hash_manifest_path.is_file():
        raise FileNotFoundError("checkpoint metadata/hash manifest is incomplete")
    metadata = _read_json(metadata_path)
    hash_manifest = _read_json(hash_manifest_path)
    if metadata.get("schema_version") != "phase27-qwen4b-checkpoint-v3":
        raise ValueError("unsupported Phase27 Qwen4B checkpoint schema")
    if metadata.get("model_id") != "Qwen/Qwen3.5-4B" or metadata.get("revision") != CONTRACT.candidates[0].revision:
        raise ValueError("Qwen4B checkpoint model/revision differs from the frozen contract")
    if metadata.get("canonical_test_accessed") is not False:
        raise ValueError("Qwen4B checkpoint does not attest canonical-test isolation")
    if int(metadata.get("seed", -1)) != CONTRACT.training_seed:
        raise ValueError("Qwen4B checkpoint seed differs from the frozen Phase27 seed")
    if not isinstance(metadata.get("telemetry"), dict):
        raise ValueError("Qwen4B checkpoint lacks hash-bound training telemetry")
    if int(metadata.get("supervised_tokens", -1)) < milestone:
        raise ValueError("Qwen4B checkpoint has not reached the requested token milestone")
    reached = {int(value) for value in metadata.get("milestones_reached", [])}
    if milestone not in reached:
        raise ValueError("Qwen4B checkpoint metadata does not record the requested milestone")
    files = hash_manifest.get("files")
    if hash_manifest.get("schema_version") != "phase27-checkpoint-hashes-v1" or not isinstance(files, dict):
        raise ValueError("unsupported or malformed Phase27 checkpoint file hash manifest")
    if _checkpoint_hash_manifest_sha(files) != hash_manifest.get("checkpoint_sha256"):
        raise ValueError("Phase27 checkpoint hash manifest digest is invalid")
    for relative, expected in files.items():
        file_path = checkpoint_dir / str(relative)
        if not file_path.is_file() or sha256_file(file_path) != expected:
            raise ValueError("Phase27 checkpoint file hash mismatch")
    adapter_path = checkpoint_dir / "adapter"
    if not adapter_path.is_dir():
        raise FileNotFoundError("Phase27 Qwen4B adapter directory is missing")
    weight_path = adapter_path / "adapter_model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError("Phase27 Qwen4B adapter weights are missing")
    adapter_files = [
        {"path": item.relative_to(ROOT).as_posix(), "sha256": sha256_file(item)}
        for item in sorted(adapter_path.rglob("*"))
        if item.is_file()
    ]
    adapter_root = adapter_path.relative_to(ROOT).as_posix()
    key = f"qwen35_4b_seed{CONTRACT.training_seed}_{milestone // 1000}k"
    return {
        "key": key,
        "model_id": metadata["model_id"],
        "revision": metadata["revision"],
        "checkpoint_type": "trained",
        "loader": "qwen",
        "adapter_path": adapter_root,
        "adapter_tree_sha256": sha256_directory(adapter_path),
        "adapter_weight_file": weight_path.relative_to(ROOT).as_posix(),
        "adapter_weight_sha256": sha256_file(weight_path),
        "adapter_files": adapter_files,
        "checkpoint_path": checkpoint_dir.relative_to(ROOT).as_posix(),
        "checkpoint_metadata_path": metadata_path.relative_to(ROOT).as_posix(),
        "checkpoint_metadata_sha256": sha256_file(metadata_path),
        "hash_manifest_path": hash_manifest_path.relative_to(ROOT).as_posix(),
        "hash_manifest_file_sha256": sha256_file(hash_manifest_path),
        "checkpoint_artifact_sha256": hash_manifest["checkpoint_sha256"],
        "training_seed": CONTRACT.training_seed,
        "checkpoint_seed": int(metadata["seed"]),
        "training_telemetry": metadata["telemetry"],
        "milestone_tokens": milestone,
        "actual_supervised_tokens": int(metadata["supervised_tokens"]),
        "actual_prompt_tokens": int(metadata.get("prompt_tokens", 0)),
        "optimizer_steps": int(metadata.get("step", 0)),
        "exposure_identity_sha256": metadata.get("exposure_identity_sha256"),
        "dataset_content_identity_sha256": metadata.get("dataset_content_identity_sha256"),
        "row_order_identity_sha256": metadata.get("row_order_identity_sha256"),
    }


def add_checkpoint_to_lock(lock: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Return a new lock with one verified post-training milestone appended."""
    key = str(candidate.get("key") or "")
    milestone = candidate.get("milestone_tokens")
    expected_key = f"qwen35_4b_seed{CONTRACT.training_seed}_{int(milestone) // 1000}k"
    if key != expected_key or int(milestone) not in set(CONTRACT.token_milestones):
        raise ValueError("post-training candidate key/milestone differs from the frozen contract")
    required = {"qwen35_4b_instruct_unadapted", "phase26_minicpm5_2b_seed2502_72k", "phase26_qwen35_08b_seed2502_72k"}
    if not required <= set(lock.get("models", {})):
        raise ValueError("baseline lock is missing one or more original candidates")
    if key in lock["models"]:
        raise ValueError("checkpoint milestone is already bound to this lock")
    extended = dict(lock)
    extended["models"] = dict(lock["models"])
    extended["models"][key] = candidate
    extension = dict(lock.get("post_training_checkpoint_extension") or {})
    additions = list(extension.get("added_candidates", []))
    if key in additions:
        raise ValueError("checkpoint milestone is already listed in the extension")
    if not extension:
        extension = {
            "baseline_lock_sha256": lock["lock_sha256"],
            "baseline_candidate_keys": sorted(lock["models"]),
            "baseline_lock_preserved_at": "artifacts/phase27_synthetic_dev_lock_baseline.json",
        }
    additions.append(key)
    extension["added_candidates"] = sorted(additions)
    extended["post_training_checkpoint_extension"] = extension
    extended["lock_sha256"] = _lock_digest(extended)
    return extended


def bind_training_checkpoint(
    *, checkpoint_dir: Path, milestone: int, lock_path: Path = OUTPUT_LOCK,
    baseline_path: Path = BASELINE_LOCK,
) -> dict[str, Any]:
    """Preserve the original baseline lock, then bind one verified trained checkpoint."""
    lock = _read_json(lock_path)
    if lock.get("schema_version") != LOCK_SCHEMA or lock.get("lock_sha256") != _lock_digest(lock):
        raise ValueError("Phase27 lock is malformed or has an invalid digest")
    if lock.get("scoring_ready") is not True or not lock.get("rows_binding", {}).get("phase27_rows_sha256"):
        raise ValueError("Cannot bind training checkpoints before Phase27 rows are hash-locked")
    validate_contract()
    if lock.get("contract_sha256") != canonical_sha(contract_dict()):
        raise ValueError("Phase27 contract changed since the baseline lock")
    candidate = verify_qwen4b_milestone_checkpoint(checkpoint_dir, milestone)
    extension = lock.get("post_training_checkpoint_extension")
    if not extension:
        if baseline_path.exists():
            if baseline_path.read_bytes() != lock_path.read_bytes():
                raise ValueError("Existing baseline snapshot differs from the initial scoring-ready active lock")
        else:
            _atomic_lock_write(baseline_path, lock_path.read_text(encoding="utf-8"))
            if baseline_path.read_bytes() != lock_path.read_bytes():
                raise ValueError("Preserved Phase27 baseline lock differs from the active initial lock")
    else:
        if not baseline_path.is_file():
            raise FileNotFoundError("Post-training extension has no preserved baseline lock file")
        preserved = _read_json(baseline_path)
        if preserved.get("lock_sha256") != extension.get("baseline_lock_sha256"):
            raise ValueError("Preserved baseline lock hash differs from extension metadata")
    extended = add_checkpoint_to_lock(lock, candidate)
    lock_path.write_text(json.dumps(extended, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"candidate": candidate["key"], "lock_sha256": extended["lock_sha256"], "baseline_lock_sha256": extended["post_training_checkpoint_extension"]["baseline_lock_sha256"]}


def _atomic_lock_write(path: Path, content: str) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def snapshot_baseline_lock(
    *, lock_path: Path = OUTPUT_LOCK, baseline_path: Path = BASELINE_LOCK
) -> dict[str, Any]:
    """Preserve the exact scoring-ready three-candidate baseline lock bytes."""
    raw = lock_path.read_bytes()
    lock = _read_json(lock_path)
    if lock.get("schema_version") != LOCK_SCHEMA or lock.get("lock_sha256") != _lock_digest(lock):
        raise ValueError("Phase27 active lock is malformed or has an invalid digest")
    if lock.get("scoring_ready") is not True or lock.get("status") != "membership_protocol_and_rows_frozen":
        raise ValueError("Baseline snapshot requires a scoring-ready materialized cohort lock")
    required = {
        "qwen35_4b_instruct_unadapted",
        "phase26_minicpm5_2b_seed2502_72k",
        "phase26_qwen35_08b_seed2502_72k",
    }
    if set(lock.get("models", {})) != required or lock.get("post_training_checkpoint_extension"):
        raise ValueError("Baseline snapshot requires exactly the frozen three-candidate initial slate")
    if lock.get("runtime_contract_hashes") != _runtime_contract_hashes():
        raise ValueError("Baseline lock runtime/source hashes are stale")
    from phase27_score_dev import verify_materialization_binding

    row_path = ROOT / lock["rows_binding"]["phase27_rows_path"]
    verify_materialization_binding(lock=lock, rows_path=row_path, root=ROOT)
    if baseline_path.exists():
        if baseline_path.read_bytes() != raw:
            raise FileExistsError("Refusing to replace a different Phase27 baseline snapshot")
    else:
        _atomic_lock_write(baseline_path, raw.decode("utf-8"))
    return {"baseline_lock_path": baseline_path, "baseline_lock_sha256": lock["lock_sha256"]}


def refresh_baseline_runtime_lock(
    *, lock_path: Path = OUTPUT_LOCK, baseline_path: Path = BASELINE_LOCK
) -> dict[str, Any]:
    """Refresh source/runtime hashes before baseline scoring without changing cohort membership."""
    if not lock_path.is_file() or not baseline_path.is_file():
        raise FileNotFoundError("Both active and preserved baseline locks are required for a runtime refresh")
    active_bytes = lock_path.read_bytes()
    if baseline_path.read_bytes() != active_bytes:
        raise ValueError("Runtime refresh is allowed only while active and baseline locks are byte-identical")
    lock = _read_json(lock_path)
    if lock.get("schema_version") != LOCK_SCHEMA or lock.get("lock_sha256") != _lock_digest(lock):
        raise ValueError("Phase27 lock is malformed or has an invalid digest")
    if lock.get("scoring_ready") is not True or lock.get("status") != "membership_protocol_and_rows_frozen":
        raise ValueError("Runtime refresh requires a scoring-ready Phase27 cohort lock")
    required = {
        "qwen35_4b_instruct_unadapted",
        "phase26_minicpm5_2b_seed2502_72k",
        "phase26_qwen35_08b_seed2502_72k",
    }
    if set(lock.get("models", {})) != required or lock.get("post_training_checkpoint_extension"):
        raise ValueError("Runtime refresh is allowed only for the initial three-candidate baseline lock")
    from phase27_score_dev import verify_materialization_binding

    row_path = ROOT / lock["rows_binding"]["phase27_rows_path"]
    verified_rows = verify_materialization_binding(lock=lock, rows_path=row_path, root=ROOT)
    lock["runtime_contract_hashes"] = _runtime_contract_hashes()
    lock["rows_binding"]["phase27_rows_sha256"] = verified_rows["rows_sha256"]
    lock["lock_sha256"] = _lock_digest(lock)
    refreshed = json.dumps(lock, indent=2, sort_keys=True) + "\n"
    _atomic_lock_write(lock_path, refreshed)
    _atomic_lock_write(baseline_path, refreshed)
    return {
        "lock_sha256": lock["lock_sha256"],
        "rows_sha256": verified_rows["rows_sha256"],
        "families": lock["membership"]["families"],
        "documents": lock["membership"]["documents"],
        "field_rows": lock["membership"]["field_rows"],
    }

def write_lock(output_path: Path = OUTPUT_LOCK) -> dict[str, Any]:
    lock = build_lock()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind-training-checkpoint", type=Path)
    parser.add_argument("--snapshot-baseline", action="store_true")
    parser.add_argument("--refresh-baseline-runtime-lock", action="store_true")
    parser.add_argument("--milestone", type=int, choices=CONTRACT.token_milestones)
    parser.add_argument("--lock", type=Path, default=OUTPUT_LOCK)
    parser.add_argument("--baseline-lock", type=Path, default=BASELINE_LOCK)
    args = parser.parse_args()
    if args.snapshot_baseline:
        result = snapshot_baseline_lock(lock_path=args.lock, baseline_path=args.baseline_lock)
        print(json.dumps({"baseline_lock_path": result["baseline_lock_path"].relative_to(ROOT).as_posix(), "baseline_lock_sha256": result["baseline_lock_sha256"]}, sort_keys=True))
        return
    if args.refresh_baseline_runtime_lock:
        result = refresh_baseline_runtime_lock(lock_path=args.lock, baseline_path=args.baseline_lock)
        print(json.dumps(result, sort_keys=True))
        return
    if args.bind_training_checkpoint:
        if args.milestone is None:
            parser.error("--milestone is required with --bind-training-checkpoint")
        result = bind_training_checkpoint(
            checkpoint_dir=args.bind_training_checkpoint,
            milestone=args.milestone,
            lock_path=args.lock,
            baseline_path=args.baseline_lock,
        )
        print(json.dumps(result, sort_keys=True))
        return
    lock = write_lock(args.lock)
    print(
        json.dumps(
            {
                "lock_path": args.lock.relative_to(ROOT).as_posix(),
                "lock_sha256": lock["lock_sha256"],
                "status": lock["status"],
                "families": lock["membership"]["families"],
                "field_rows": lock["membership"]["field_rows"],
                "scoring_ready": lock["scoring_ready"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
