#!/usr/bin/env python3
"""Export the verified Phase 19 training pool for Phase 27 Qwen3.5-4B.

The exporter verifies the frozen Phase 25 pool identity, reconstructs its
evaluation-component exclusions from identity-only prediction metadata, then
exports only explicitly redistributable, commercially permitted and Qwen-BPE-
verified Phase 19 rows from categories B, C and D. Category E and the sealed
canonical test are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PHASE19_RESERVOIR_MANIFEST = Path("artifacts/phase19_reservoir_manifest.json")
PHASE19_EVAL_MANIFEST = Path("artifacts/phase19_eval_manifest.json")
PHASE25_TRAIN_MANIFEST = Path("data/phase25/train/manifest.json")
PHASE25_EVAL_MANIFEST = Path("artifacts/phase25_eval_manifest.json")
DEFAULT_OUTPUT = Path("data/phase27/train/phase19_full_eligible.jsonl")
TRAINER_SCHEMA = "phase27-qwen4b-training-rows-v1"
EXPORT_SCHEMA = "phase27-full-training-export-v1"
MAX_SEQ_LEN = 4_608
RESERVOIR_CATEGORIES = (
    "A_historical_admitted",
    "B_forge_v2_synthetic",
    "C_natural_upstream_human",
    "D_natural_verified_generated",
)
EXPORT_CATEGORIES = (
    "B_forge_v2_synthetic",
    "C_natural_upstream_human",
    "D_natural_verified_generated",
)
OUTPUT_FIELDS = ("record_id", "field_name", "prompt", "completion", "supervised_tokens")
COHORT_SHAPES = {
    "dev_natural": (500, 500),
    "dev_synthetic": (95, 19),
    "research_natural": (500, 500),
    "research_synthetic": (81, 19),
    "screen_natural": (120, 120),
    "screen_synthetic": (71, 12),
}
IDENTITY_FIELDS = frozenset({"request_id", "document_id", "field_name"})


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _skip_json_value(text: str, offset: int) -> int:
    """Skip a JSON value without decoding or retaining its payload."""
    decoder = json.JSONDecoder()
    size = len(text)
    while offset < size and text[offset].isspace():
        offset += 1
    if offset >= size:
        raise ValueError("Missing JSON value")
    start = offset
    char = text[offset]
    if char == '"':
        offset += 1
        while offset < size:
            if text[offset] == "\\":
                offset += 2
                continue
            if text[offset] == '"':
                return offset + 1
            offset += 1
        raise ValueError("Unterminated JSON string")
    if char == "{":
        offset += 1
        while True:
            while offset < size and (text[offset].isspace() or text[offset] == ","):
                offset += 1
            if offset < size and text[offset] == "}":
                return offset + 1
            _, offset = decoder.raw_decode(text, offset)
            while offset < size and text[offset].isspace():
                offset += 1
            if offset >= size or text[offset] != ":":
                raise ValueError("Malformed JSON object")
            offset = _skip_json_value(text, offset + 1)
    if char == "[":
        offset += 1
        while True:
            while offset < size and (text[offset].isspace() or text[offset] == ","):
                offset += 1
            if offset < size and text[offset] == "]":
                return offset + 1
            offset = _skip_json_value(text, offset)
    while offset < size and text[offset] not in ",}]" and not text[offset].isspace():
        offset += 1
    if offset == start:
        raise ValueError("Malformed JSON value")
    return offset


def identity_fields_only(line: str) -> dict[str, Any]:
    """Read only request, document and field identity from a prediction row."""
    decoder = json.JSONDecoder()
    offset = 0
    while offset < len(line) and line[offset].isspace():
        offset += 1
    if offset >= len(line) or line[offset] != "{":
        raise ValueError("Expected a prediction JSON object")
    offset += 1
    found: dict[str, Any] = {}
    while True:
        while offset < len(line) and (line[offset].isspace() or line[offset] == ","):
            offset += 1
        if offset < len(line) and line[offset] == "}":
            return found
        key, offset = decoder.raw_decode(line, offset)
        if not isinstance(key, str):
            raise ValueError("Malformed prediction object key")
        while offset < len(line) and line[offset].isspace():
            offset += 1
        if offset >= len(line) or line[offset] != ":":
            raise ValueError("Malformed prediction object")
        value_start = offset + 1
        while value_start < len(line) and line[value_start].isspace():
            value_start += 1
        if key in IDENTITY_FIELDS:
            if key in found:
                raise ValueError("Duplicate prediction identity field")
            found[key], offset = decoder.raw_decode(line, value_start)
        else:
            offset = _skip_json_value(line, value_start)


def registry_rows(registry_path: Path) -> list[sqlite3.Row]:
    connection = sqlite3.connect(f"file:{registry_path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        cursor = connection.execute(
            "SELECT slot_uid, record_id, document_id, source_record_id, field_name, "
            "field_type, language, family_key, source_family, counterfactual_group, "
            "reservoir_category, source_license, partition_role, training_compatible, "
            "supervised_tokens, prompt_tokens, file_path, byte_offset "
            "FROM slots WHERE partition_role='train' AND training_compatible=1 "
            "AND supervised_tokens IS NOT NULL AND supervised_tokens>0 "
            "AND reservoir_category IN (?, ?, ?, ?) ORDER BY slot_uid",
            RESERVOIR_CATEGORIES,
        )
        return cursor.fetchall()
    finally:
        connection.close()


def verified_eval_identity(
    *, repo_root: Path,
    eval_manifest: dict[str, Any],
    rows_by_record_field: dict[tuple[str, str], list[sqlite3.Row]],
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    keys = {kind: set() for kind in ("family", "document", "record", "source_record", "cf")}
    prediction_inputs: list[dict[str, Any]] = []
    expected_cohorts = eval_manifest.get("cohorts", {})
    if set(expected_cohorts) != set(COHORT_SHAPES):
        raise ValueError("Phase 25 frozen cohort list differs from the Phase 27 exclusion contract")

    for cohort_name, (expected_fields, expected_docs) in COHORT_SHAPES.items():
        stage = cohort_name.split("_", maxsplit=1)[0]
        paths = sorted((repo_root / "data/phase25/predictions").glob(
            f"*/{stage}/{cohort_name}.jsonl"
        ))
        if not paths:
            raise FileNotFoundError(f"Phase 25 identity-only predictions are missing: {cohort_name}")
        expected = expected_cohorts[cohort_name]
        if int(expected.get("fields", -1)) != expected_fields or int(expected.get("documents", -1)) != expected_docs:
            raise ValueError(f"Phase 25 cohort shape differs from the frozen manifest: {cohort_name}")

        pair_sets: list[set[tuple[str, str]]] = []
        valid_natural_records: list[set[tuple[str, str, str]]] = []
        for path in paths:
            pairs: set[tuple[str, str]] = set()
            triples: set[tuple[str, str, str]] = set()
            request_ids: set[str] = set()
            document_ids: set[str] = set()
            row_count = 0
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    try:
                        item = identity_fields_only(line)
                    except (ValueError, json.JSONDecodeError) as exc:
                        raise ValueError(f"Malformed identity at {path}:{line_number}") from exc
                    document_id = item.get("document_id")
                    field_name = item.get("field_name")
                    if not all(isinstance(value, str) and value for value in (document_id, field_name)):
                        raise ValueError(f"Missing document/field identity at {path}:{line_number}")
                    pairs.add((document_id, field_name))
                    document_ids.add(document_id)
                    row_count += 1
                    request_id = item.get("request_id")
                    if isinstance(request_id, str) and request_id:
                        triples.add((request_id, document_id, field_name))
                        request_ids.add(request_id)

            if row_count != expected_fields or len(pairs) != expected_fields or len(document_ids) != expected_docs:
                raise ValueError(f"Prediction identity shape differs from the frozen cohort: {path}")
            pair_sets.append(pairs)
            if cohort_name.endswith("_natural") and len(request_ids) == expected_fields:
                valid = all(
                    any(row["document_id"] == document_id for row in rows_by_record_field.get(
                        (request_id, field_name), ()
                    ))
                    for request_id, document_id, field_name in triples
                )
                if valid and len(triples) == expected_fields:
                    valid_natural_records.append(triples)
            prediction_inputs.append({
                "path": path.relative_to(repo_root).as_posix(),
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
                "cohort": cohort_name,
                "identity_fields_only": True,
            })

        if any(value != pair_sets[0] for value in pair_sets[1:]):
            raise ValueError(f"Candidate prediction files disagree on frozen cohort membership: {cohort_name}")
        if cohort_name.endswith("_natural"):
            if not valid_natural_records:
                raise ValueError(f"No source-linked natural identity file remains for {cohort_name}")
            if any(value != valid_natural_records[0] for value in valid_natural_records[1:]):
                raise ValueError(f"Candidate request identities disagree for {cohort_name}")
            for record_id, document_id, field_name in valid_natural_records[0]:
                matches = rows_by_record_field.get((record_id, field_name), ())
                if not any(row["document_id"] == document_id for row in matches):
                    raise ValueError(f"Frozen natural identity is not in the Phase 19 registry: {cohort_name}")
                keys["record"].add(record_id)
                keys["document"].add(document_id)
                for row in matches:
                    if row["family_key"]:
                        keys["family"].add(str(row["family_key"]))
                    if row["source_family"]:
                        keys["family"].add(str(row["source_family"]))
                    if row["source_record_id"]:
                        keys["source_record"].add(str(row["source_record_id"]))
                    if row["counterfactual_group"]:
                        keys["cf"].add(str(row["counterfactual_group"]))

    synthetic_families = eval_manifest.get("synthetic_family_allocation", {})
    for stage in ("screen", "dev", "research"):
        families = synthetic_families.get(stage)
        if not isinstance(families, list) or not families:
            raise ValueError(f"Frozen synthetic family allocation is missing for {stage}")
        keys["family"].update(str(value) for value in families)
    return keys, prediction_inputs


def export_training_pool(
    *, repo_root: Path = ROOT, output: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    repo_root = repo_root.resolve(strict=True)
    paths = {
        "reservoir_manifest": repo_root / PHASE19_RESERVOIR_MANIFEST,
        "phase19_eval_manifest": repo_root / PHASE19_EVAL_MANIFEST,
        "phase25_train_manifest": repo_root / PHASE25_TRAIN_MANIFEST,
        "phase25_eval_manifest": repo_root / PHASE25_EVAL_MANIFEST,
    }
    documents = {name: read_json(path) for name, path in paths.items()}
    reservoir = documents["reservoir_manifest"]
    phase19_eval = documents["phase19_eval_manifest"]
    phase25_train = documents["phase25_train_manifest"]
    phase25_eval = documents["phase25_eval_manifest"]

    if reservoir.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 19 reservoir manifest does not attest sealed-test isolation")
    if phase19_eval.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 19 evaluation manifest does not attest sealed-test isolation")
    if phase25_train.get("canonical_test_accessed") is not False or phase25_train.get("category_e_used") is not False:
        raise ValueError("Phase 25 training manifest does not attest sealed-test/category-E isolation")
    if phase25_eval.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 25 evaluation manifest does not attest sealed-test isolation")
    if phase25_eval.get("prior_protected_confirmation_rows_opened") is not False:
        raise ValueError("Phase 25 evaluation manifest does not attest protected-confirmation isolation")

    registry_value = reservoir.get("registry_sqlite")
    if not isinstance(registry_value, str):
        raise ValueError("Phase 19 registry path is missing")
    registry_path = (repo_root / registry_value).resolve(strict=True)
    if not registry_path.is_relative_to(repo_root):
        raise ValueError("Phase 19 registry path escapes the repository")
    expected_hashes = {
        "phase19_registry_sha256": sha256_file(registry_path),
        "phase19_reservoir_manifest_sha256": sha256_file(paths["reservoir_manifest"]),
        "phase25_eval_manifest_sha256": sha256_file(paths["phase25_eval_manifest"]),
    }
    for key, actual in expected_hashes.items():
        if phase25_train.get(key) != actual:
            raise ValueError(f"Phase 25 training manifest does not bind {key}")
    frozen_reservoir = phase25_eval.get("training_reservoir", {})
    if (
        frozen_reservoir.get("registry_sha256") != expected_hashes["phase19_registry_sha256"]
        or frozen_reservoir.get("reservoir_manifest_sha256")
        != expected_hashes["phase19_reservoir_manifest_sha256"]
    ):
        raise ValueError("Phase 25 frozen training-pool provenance differs from the current Phase 19 source")

    source_files: dict[str, dict[str, Any]] = {}
    category_specs = reservoir.get("categories", {})
    for category in RESERVOIR_CATEGORIES:
        spec = category_specs.get(category)
        if not isinstance(spec, dict):
            raise ValueError(f"Phase 19 source file is missing for {category}")
        relative = spec.get("jsonl")
        if not isinstance(relative, str):
            raise ValueError(f"Phase 19 source path is invalid for {category}")
        source_path = (repo_root / relative).resolve(strict=True)
        if not source_path.is_relative_to(repo_root) or sha256_file(source_path) != spec.get("jsonl_sha256"):
            raise ValueError(f"Phase 19 source content hash differs for {category}")
        source_files[category] = {
            "path": Path(relative).as_posix(),
            "sha256": spec["jsonl_sha256"],
            "rows": int(spec["rows"]),
            "supervised_tokens": int(spec["total_supervised_tokens"]),
            "size": source_path.stat().st_size,
            "role": "training-source" if category in EXPORT_CATEGORIES else "license-audit-only",
        }

    historical_audit = {
        "rows": 0,
        "redistribution_allowed_true": 0,
        "commercial_allowed_true": 0,
        "bpe_verified_true": 0,
        "all_strict_flags_true": 0,
        "source_license_counts": Counter(),
    }
    historical_path = (repo_root / source_files["A_historical_admitted"]["path"]).resolve(strict=True)
    with historical_path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            payload = json.loads(line)
            historical_audit["rows"] += 1
            for flag in ("redistribution_allowed", "commercial_allowed", "bpe_verified"):
                if payload.get(flag) is True:
                    historical_audit[f"{flag}_true"] += 1
            if all(payload.get(flag) is True for flag in (
                "redistribution_allowed", "commercial_allowed", "bpe_verified"
            )):
                historical_audit["all_strict_flags_true"] += 1
            historical_audit["source_license_counts"][str(payload.get("source_license", "unknown"))] += 1
    if historical_audit["rows"] != source_files["A_historical_admitted"]["rows"]:
        raise ValueError("Phase 19 category A audit row count differs from the frozen source manifest")
    if historical_audit["all_strict_flags_true"]:
        raise ValueError("Phase 19 category A contains explicitly qualified rows; extend export review first")

    rows = registry_rows(registry_path)
    rows_by_record_field: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        rows_by_record_field[(str(row["record_id"]), str(row["field_name"]))].append(row)
    eval_keys, prediction_inputs = verified_eval_identity(
        repo_root=repo_root,
        eval_manifest=phase25_eval,
        rows_by_record_field=rows_by_record_field,
    )

    pool_counts: Counter[str] = Counter()
    pool_hashes: list[str] = []
    eval_exclusions: Counter[str] = Counter()
    qualified_rows: list[sqlite3.Row] = []
    for row in rows:
        reason = None
        for field, kind in (
            ("family_key", "family"), ("source_family", "family"),
            ("document_id", "document"), ("record_id", "record"),
            ("source_record_id", "source_record"), ("counterfactual_group", "cf"),
        ):
            value = str(row[field] or "")
            if value and value in eval_keys[kind]:
                reason = kind
                break
        if reason:
            eval_exclusions[reason] += 1
            continue
        qualified_rows.append(row)
        pool_counts[str(row["reservoir_category"])] += 1
        pool_hashes.append(sha256_text(f"{row['record_id']}\x1f{row['field_name']}"))

    pool_summary = frozen_reservoir
    if (
        len(qualified_rows) != int(pool_summary.get("eligible_fields_after_eval_component_exclusion", -1))
        or dict(sorted(pool_counts.items())) != pool_summary.get("eligible_fields_by_source_category")
        or sha256_text("\n".join(sorted(pool_hashes))) != pool_summary.get("eligible_pool_identity_sha256")
        or dict(sorted(eval_exclusions.items())) != pool_summary.get("excluded_eval_component_matches")
    ):
        raise ValueError("Reconstructed Phase 25 train-only pool differs from its frozen identity and exclusions")

    category_manifest_counts = pool_summary["eligible_fields_by_source_category"]
    selected_lines: list[str] = []
    selected_identities: set[tuple[str, str]] = set()
    selected_tokens = 0
    license_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    category_tokens: Counter[str] = Counter()
    ordered_identities: list[tuple[str, str]] = []
    source_handles: dict[Path, Any] = {}
    output_path = output if output.is_absolute() else repo_root / output
    output_path = output_path.resolve()
    if not output_path.is_relative_to(repo_root):
        raise ValueError("Phase 27 output path escapes the repository")
    manifest_path = output_path.with_suffix(".manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing Phase 27 training export: {output_path}")

    try:
        for row in qualified_rows:
            category = str(row["reservoir_category"])
            if category not in EXPORT_CATEGORIES:
                continue
            source_spec = source_files[category]
            source_path = (repo_root / source_spec["path"]).resolve(strict=True)
            row_path = (repo_root / str(row["file_path"])).resolve(strict=True)
            if row_path != source_path:
                raise ValueError(f"Registry source file differs from the manifest for {category}")
            if row_path not in source_handles:
                source_handles[row_path] = row_path.open("rb")
            stream = source_handles[row_path]
            stream.seek(int(row["byte_offset"]))
            payload = json.loads(stream.readline())
            if not isinstance(payload, dict):
                raise ValueError(f"Phase 19 row payload is not an object for {category}")
            if (
                payload.get("record_id") != row["record_id"]
                or payload.get("document_id") != row["document_id"]
                or payload.get("field_name") != row["field_name"]
                or payload.get("partition_role") != "train"
                or payload.get("training_compatible") is not True
                or payload.get("reservoir_category") != category
                or payload.get("supervised_tokens") != row["supervised_tokens"]
            ):
                raise ValueError(f"Phase 19 JSONL metadata differs from the registry for {category}")
            if not all(payload.get(flag) is True for flag in (
                "redistribution_allowed", "commercial_allowed", "bpe_verified"
            )):
                raise ValueError(f"Phase 19 row lacks explicit data-use/BPE qualification for {category}")
            tokens = row["supervised_tokens"]
            prompt_tokens = row["prompt_tokens"]
            if (
                isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1
                or isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens < 1
                or prompt_tokens + tokens > MAX_SEQ_LEN
            ):
                raise ValueError(f"Phase 19 row violates the frozen sequence/token contract for {category}")
            if (
                not isinstance(payload.get("prompt"), str) or not payload["prompt"].strip()
                or not isinstance(payload.get("completion"), str) or not payload["completion"].strip()
            ):
                raise ValueError(f"Phase 19 row has an empty prompt/completion for {category}")
            if "completion_no_eos" in payload and payload["completion"] != f"{payload['completion_no_eos']}<|im_end|>":
                raise ValueError(f"Phase 19 completion EOS contract differs for {category}")
            identity = (str(row["record_id"]), str(row["field_name"]))
            if identity in selected_identities:
                raise ValueError("Duplicate Phase 27 training row identity after qualification")
            selected_identities.add(identity)
            ordered_identities.append(identity)
            minimal = {
                "record_id": identity[0],
                "field_name": identity[1],
                "prompt": payload["prompt"],
                "completion": payload["completion"],
                "supervised_tokens": tokens,
            }
            selected_lines.append(json.dumps(minimal, ensure_ascii=False, sort_keys=True) + "\n")
            selected_tokens += tokens
            category_counts[category] += 1
            category_tokens[category] += tokens
            type_counts[str(row["field_type"])] += 1
            language_counts[str(row["language"] or "unknown")] += 1
            license_counts[str(payload.get("source_license", "unknown"))] += 1
    finally:
        for stream in source_handles.values():
            stream.close()

    if not selected_lines:
        raise ValueError("No explicitly qualified Phase 19 training rows remain")
    expected_export_counts = {
        category: int(category_manifest_counts[category]) for category in EXPORT_CATEGORIES
    }
    if dict(sorted(category_counts.items())) != dict(sorted(expected_export_counts.items())):
        raise ValueError("Strictly licensed Phase 27 export counts differ from the frozen Phase25 B/C/D pool")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_fd, output_temp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    manifest_fd, manifest_temp_name = tempfile.mkstemp(prefix=f".{manifest_path.name}.", dir=manifest_path.parent)
    output_temp = Path(output_temp_name)
    manifest_temp = Path(manifest_temp_name)
    for descriptor in (output_fd, manifest_fd):
        os.close(descriptor)
    try:
        with output_temp.open("w", encoding="utf-8") as target:
            target.writelines(selected_lines)
            target.flush()
            os.fsync(target.fileno())
        manifest = {
            "schema_version": EXPORT_SCHEMA,
            "trainer_schema_version": TRAINER_SCHEMA,
            "model_id": "Qwen/Qwen3.5-4B",
            "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "source_pool": "Phase 19 partition_role=train, training_compatible=true, categories B/C/D",
            "phase19_reservoir_manifest_sha256": expected_hashes["phase19_reservoir_manifest_sha256"],
            "phase19_eval_manifest_sha256": sha256_file(paths["phase19_eval_manifest"]),
            "phase19_registry_sha256": expected_hashes["phase19_registry_sha256"],
            "phase25_train_manifest_sha256": sha256_file(paths["phase25_train_manifest"]),
            "phase25_eval_manifest_sha256": expected_hashes["phase25_eval_manifest_sha256"],
            "phase25_eval_pool_identity_sha256": pool_summary["eligible_pool_identity_sha256"],
            "phase25_eval_cohort_hashes": {
                name: phase25_eval["cohorts"][name]["sha256"] for name in sorted(COHORT_SHAPES)
            },
            "phase25_prediction_identity_sources": prediction_inputs,
            "phase25_eval_exclusion_counts": dict(sorted(eval_exclusions.items())),
            "phase25_eval_identity_rows_verified": True,
            "source_files": source_files,
            "category_e_used": False,
            "category_a_excluded_for_missing_explicit_redistribution_commercial_and_bpe_flags": True,
            "category_a_license_audit": {
                **{key: value for key, value in historical_audit.items() if key != "source_license_counts"},
                "source_license_counts": dict(sorted(historical_audit["source_license_counts"].items())),
            },
            "strict_data_use_flags": {
                "redistribution_allowed": True,
                "commercial_allowed": True,
                "bpe_verified": True,
            },
            "source_license_counts": dict(sorted(license_counts.items())),
            "rows": len(selected_lines),
            "selected_supervised_tokens": selected_tokens,
            "selected_supervised_tokens_by_category": dict(sorted(category_tokens.items())),
            "rows_by_category": dict(sorted(category_counts.items())),
            "rows_by_field_type": dict(sorted(type_counts.items())),
            "rows_by_language": dict(sorted(language_counts.items())),
            "unique_identity_count": len(selected_identities),
            "identity_set_sha256": sha256_json(sorted(selected_identities)),
            "ordered_identity_sha256": sha256_json(ordered_identities),
            "output_sha256": sha256_file(output_temp),
            "output_bytes": output_temp.stat().st_size,
            "sequence_limit": MAX_SEQ_LEN,
            "canonical_test_accessed": False,
            "protected_confirmation_accessed": False,
            "protected_reserve_accessed": False,
            "phase19_category_e_accessed": False,
        }
        with manifest_temp.open("w", encoding="utf-8") as target:
            target.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(output_temp, output_path)
        os.replace(manifest_temp, manifest_path)
    except Exception:
        output_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = export_training_pool(output=args.output)
    print(json.dumps({
        "output": str(args.output),
        "rows": result["rows"],
        "selected_supervised_tokens": result["selected_supervised_tokens"],
        "rows_by_category": result["rows_by_category"],
        "output_sha256": result["output_sha256"],
        "manifest": str(args.output.with_suffix(".manifest.json")),
        "canonical_test_accessed": False,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
