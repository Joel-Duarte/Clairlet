"""Freeze Phase 26 natural cohort membership from identity metadata only.

This utility reads the Phase 19 natural evaluation inventory and the Phase 25
natural development membership file. It accesses only stable IDs and coarse
cohort metadata; it never reads document text or target/label values. It writes
aggregate denominators and non-reversible membership digests, not cohort rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PHASE19_MANIFEST = ROOT / "artifacts/phase19_eval_manifest.json"
DEFAULT_PHASE19_ROWS = ROOT / "data/phase19/eval/fresh_natural_eval.jsonl"
DEFAULT_OUTPUT = ROOT / "artifacts/phase26_natural_eval_manifest.json"
SPLIT_SEED = "phase26-natural-family-split-20261203-v1"
FAMILY_TARGET = 300
IDENTITY_KEYS = (
    "family_key",
    "document_id",
    "record_id",
    "source_record_id",
    "counterfactual_group",
)
REQUIRED_KEYS = (
    "family_key",
    "document_id",
    "record_id",
    "source_record_id",
    "field_name",
    "field_type",
    "language",
    "source_dataset",
)


def _skip_json_value(line: str, offset: int) -> int:
    """Skip a JSON value without decoding or materializing its contents."""
    while offset < len(line) and line[offset].isspace():
        offset += 1
    if offset >= len(line):
        raise ValueError("Unexpected end of JSONL row")
    if line[offset] == '"':
        offset += 1
        escaped = False
        while offset < len(line):
            char = line[offset]
            offset += 1
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return offset
        raise ValueError("Unterminated JSON string")
    if line[offset] in "[{":
        stack = ["]" if line[offset] == "[" else "}"]
        offset += 1
        in_string = False
        escaped = False
        while offset < len(line):
            char = line[offset]
            offset += 1
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "[":
                stack.append("]")
            elif char == "{":
                stack.append("}")
            elif char in "]}":
                if not stack or char != stack.pop():
                    raise ValueError("Unbalanced JSON value")
                if not stack:
                    return offset
        raise ValueError("Unterminated JSON container")
    while offset < len(line) and line[offset] not in ",}]" and not line[offset].isspace():
        offset += 1
    return offset


def _metadata_object(line: str, allowed: set[str]) -> dict[str, Any]:
    """Decode only allow-listed top-level properties from a JSON object."""
    decoder = json.JSONDecoder()
    offset = 0
    while offset < len(line) and line[offset].isspace():
        offset += 1
    if offset >= len(line) or line[offset] != "{":
        raise ValueError("Expected a JSON object")
    offset += 1
    result: dict[str, Any] = {}
    while True:
        while offset < len(line) and (line[offset].isspace() or line[offset] == ","):
            offset += 1
        if offset >= len(line):
            raise ValueError("Unterminated JSON object")
        if line[offset] == "}":
            return result
        key, offset = decoder.raw_decode(line, offset)
        while offset < len(line) and line[offset].isspace():
            offset += 1
        if offset >= len(line) or line[offset] != ":":
            raise ValueError("Expected colon after JSON key")
        offset += 1
        while offset < len(line) and line[offset].isspace():
            offset += 1
        if key in allowed:
            value, offset = decoder.raw_decode(line, offset)
            result[key] = value
        else:
            offset = _skip_json_value(line, offset)


def _read_metadata_rows(path: Path, *, include_coverage: bool = False) -> list[dict[str, Any]]:
    """Read only stable IDs, plus coarse candidate coverage metadata if requested."""
    rows: list[dict[str, Any]] = []
    allowed = set(IDENTITY_KEYS) | {"field_name"}
    required = set(REQUIRED_KEYS[:5])
    if include_coverage:
        coverage_keys = {"field_type", "language", "source_dataset"}
        allowed.update(coverage_keys)
        required.update(coverage_keys)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = _metadata_object(line, allowed)
            missing = [key for key in required if not row.get(key)]
            if missing:
                raise ValueError(f"{path}:{line_number} missing required metadata keys: {missing}")
            rows.append(row)
    return rows


def _digest(values: list[Any]) -> str:
    canonical = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _json_sha256(value: dict[str, Any]) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _identity_sets(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    return {
        key: {str(row[key]) for row in rows if row.get(key) is not None}
        for key in IDENTITY_KEYS
    }


def _family_membership_digest(rows: list[dict[str, Any]]) -> str:
    return _digest(sorted({str(row["family_key"]) for row in rows}))


def _row_membership_digest(rows: list[dict[str, Any]]) -> str:
    members = sorted(
        (
            str(row["family_key"]),
            str(row["document_id"]),
            str(row["record_id"]),
            str(row["source_record_id"]),
            str(row.get("counterfactual_group") or ""),
            str(row["field_name"]),
        )
        for row in rows
    )
    return _digest(members)


def _counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "field_rows": len(rows),
        "documents": len({str(row["document_id"]) for row in rows}),
        "families": len({str(row["family_key"]) for row in rows}),
        "by_field_type": dict(sorted(Counter(str(row["field_type"]) for row in rows).items())),
        "by_language": dict(sorted(Counter(str(row["language"]) for row in rows).items())),
        "by_source_dataset": dict(
            sorted(Counter(str(row["source_dataset"]) for row in rows).items())
        ),
        "family_membership_sha256": _family_membership_digest(rows),
        "row_membership_sha256": _row_membership_digest(rows),
    }


def build_manifest(
    *, phase19_rows_path: Path, phase25_dev_rows_path: Path, output_path: Path
) -> dict[str, Any]:
    phase19_manifest = json.loads(PHASE19_MANIFEST.read_text(encoding="utf-8"))
    phase19_partition = phase19_manifest["partitions"]["fresh_natural_eval"]
    actual_source_sha256 = hashlib.sha256(phase19_rows_path.read_bytes()).hexdigest()
    if actual_source_sha256 != phase19_partition["sha256"]:
        raise ValueError("Phase 19 candidate inventory hash differs from its manifest")

    candidates = _read_metadata_rows(phase19_rows_path, include_coverage=True)
    old_dev = _read_metadata_rows(phase25_dev_rows_path)
    if len(candidates) != int(phase19_partition["rows"]):
        raise ValueError("Phase 19 candidate row count differs from its manifest")
    if len({str(row["family_key"]) for row in candidates}) != int(
        phase19_partition["unique_families"]
    ):
        raise ValueError("Phase 19 candidate family count differs from its manifest")
    if len(old_dev) != 500:
        raise ValueError("Phase 25 natural dev identity input must contain 500 membership rows")

    candidate_ids = _identity_sets(candidates)
    old_dev_ids = _identity_sets(old_dev)
    overlaps = {
        key: len(candidate_ids[key] & old_dev_ids[key])
        for key in IDENTITY_KEYS
    }
    if any(overlaps.values()):
        raise ValueError(f"Phase 19 candidates overlap Phase 25 dev identifiers: {overlaps}")

    families = {str(row["family_key"]) for row in candidates}
    if len(families) < FAMILY_TARGET * 2:
        raise ValueError("Too few eligible families for the frozen dev/confirmation targets")
    ranked_families = sorted(
        families,
        key=lambda family: (
            hashlib.sha256(f"{SPLIT_SEED}\0{family}".encode("utf-8")).hexdigest(),
            family,
        ),
    )
    assigned = {
        "fresh_natural_dev": set(ranked_families[:FAMILY_TARGET]),
        "fresh_natural_confirmation": set(
            ranked_families[FAMILY_TARGET : FAMILY_TARGET * 2]
        ),
        "unassigned_reserve": set(ranked_families[FAMILY_TARGET * 2 :]),
    }
    partitions = {
        name: [row for row in candidates if str(row["family_key"]) in family_keys]
        for name, family_keys in assigned.items()
    }

    split_ids = {name: _identity_sets(rows) for name, rows in partitions.items()}
    pairwise_overlap_checks: dict[str, dict[str, int]] = {}
    names = list(partitions)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            pairwise_overlap_checks[f"{left}__{right}"] = {
                key: len(split_ids[left][key] & split_ids[right][key])
                for key in IDENTITY_KEYS
            }
    if any(
        count
        for pair in pairwise_overlap_checks.values()
        for count in pair.values()
    ):
        raise ValueError(f"Split partitions are not identity-disjoint: {pairwise_overlap_checks}")

    p25_dev_identity_digest = _digest(
        sorted(
            (
                str(row["family_key"]),
                str(row["document_id"]),
                str(row["record_id"]),
                str(row["source_record_id"]),
                str(row.get("counterfactual_group") or ""),
                str(row["field_name"]),
            )
            for row in old_dev
        )
    )
    cohort_contract = {
        "selection_unit": "family_key; carry every candidate field row and document in family",
        "assignment_seed": SPLIT_SEED,
        "assignment_order": "ascending SHA-256(seed + NUL + family_key), with family_key tie-break",
        "family_targets": {
            "fresh_natural_dev": FAMILY_TARGET,
            "fresh_natural_confirmation": FAMILY_TARGET,
            "unassigned_reserve": len(families) - FAMILY_TARGET * 2,
        },
        "phase25_dev_exclusion_keys": list(IDENTITY_KEYS),
        "required_identity_disjointness_keys": list(IDENTITY_KEYS),
        "phase19_source_partition": "fresh_natural_eval",
        "phase19_declared_train_family_overlap": 0,
    }
    evaluation_contract = {
        "request_unit": "complete document with all candidate requested fields",
        "primary_metric": "all-requested exact document accuracy",
        "primary_pass_rule": (
            "Every requested field has exact typed value and canonical state/status; "
            "omitted, invalid, wrong-status, or wrong-value fields fail the document."
        ),
        "secondary_metrics": [
            "field exact value plus status",
            "status accuracy",
            "structural validity",
            "evidence support on present fields",
            "completion and invalid-output rates",
        ],
        "reporting_slices": ["source", "language", "field type", "document length", "seed"],
        "separation": "natural cohorts reported separately from synthetic and historical cohorts",
        "confirmation_rule": "one score after model, prompt, schema, decode, and analysis lock",
        "runtime_model_and_prompt_lock": "required before any scoring; not set by this membership freeze",
    }
    contract_sha256 = _json_sha256(
        {"cohort_selection": cohort_contract, "evaluation": evaluation_contract}
    )
    manifest = {
        "schema_version": "phase26-natural-eval-membership-v2",
        "status": "metadata_membership_frozen_payloads_not_materialized",
        "canonical_test_accessed": False,
        "phase25_protected_research_accessed": False,
        "scoring_performed": False,
        "seed": SPLIT_SEED,
        "assignment_rule": (
            "Sort unique Phase 19 family_key values by SHA-256(seed + NUL + family_key); "
            "assign first 300 to dev, next 300 to confirmation, remainder to reserve."
        ),
        "frozen_contract": {
            "sha256": contract_sha256,
            "cohort_selection": cohort_contract,
            "evaluation": evaluation_contract,
        },
        "membership_fields_used": list(IDENTITY_KEYS)
        + ["field_name", "field_type", "language", "source_dataset"],
        "payload_fields_read": [],
        "phase19_source": {
            "manifest": str(PHASE19_MANIFEST.relative_to(ROOT)),
            "partition": "fresh_natural_eval",
            "declared_rows": phase19_partition["rows"],
            "declared_families": phase19_partition["unique_families"],
            "declared_sha256": phase19_partition["sha256"],
            "train_family_overlap_declared": phase19_manifest["disjointness_checks"][
                "train_vs_fresh_natural_eval_family_overlap"
            ],
            "text_or_semantic_near_duplicate_overlap": "not_audited_in_metadata_only_task",
        },
        "phase25_dev_exclusion": {
            "cohort": "dev_natural",
            "identity_rows_read": len(old_dev),
            "identity_families_read": len(old_dev_ids["family_key"]),
            "identifier_membership_sha256": p25_dev_identity_digest,
            "candidate_overlap_by_identity_key": overlaps,
        },
        "partition_identity_disjointness": pairwise_overlap_checks,
        "leakage_scope": {
            "proved": [
                "zero exact stable-ID overlap with Phase 25 natural development",
                "zero exact stable-ID overlap among dev, confirmation, and reserve",
                "zero Phase 19 train-family overlap as declared by the Phase 19 manifest",
            ],
            "not_assessed": [
                "text or semantic near-duplicate overlap",
                "historical partition membership beyond Phase 19 manifest declarations",
            ],
        },
        "cohort_manifest_files": {
            "fresh_natural_dev": "artifacts/phase26_natural_dev_manifest.json",
            "fresh_natural_confirmation": "artifacts/phase26_natural_confirmation_manifest.json",
        },
        "partitions": {name: _counts(rows) for name, rows in partitions.items()},
        "scope_note": (
            "Manifest freezes only membership hashes and aggregate metadata. It does not "
            "materialize evaluation rows or contain labels, predictions, or document text."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    master_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    cohort_manifest_names = {
        "fresh_natural_dev": "phase26_natural_dev_manifest.json",
        "fresh_natural_confirmation": "phase26_natural_confirmation_manifest.json",
    }
    for partition_name, filename in cohort_manifest_names.items():
        cohort_manifest = {
            "schema_version": "phase26-natural-cohort-membership-v1",
            "status": manifest["status"],
            "cohort": partition_name,
            "canonical_test_accessed": False,
            "phase25_protected_research_accessed": False,
            "scoring_performed": False,
            "master_manifest": str(output_path.relative_to(ROOT)),
            "master_manifest_sha256": master_sha256,
            "source": manifest["phase19_source"],
            "phase25_dev_exclusion": manifest["phase25_dev_exclusion"],
            "frozen_contract": manifest["frozen_contract"],
            "partition_identity_disjointness": manifest[
                "partition_identity_disjointness"
            ],
            "leakage_scope": manifest["leakage_scope"],
            "membership": manifest["partitions"][partition_name],
        }
        cohort_path = output_path.parent / filename
        cohort_path.write_text(
            json.dumps(cohort_manifest, indent=2, ensure_ascii=False) + "\n"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase19-rows", type=Path, default=DEFAULT_PHASE19_ROWS)
    parser.add_argument(
        "--phase25-dev-rows",
        type=Path,
        required=True,
        help="Phase 25 natural dev file; only stable identity keys are used",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = build_manifest(
        phase19_rows_path=args.phase19_rows,
        phase25_dev_rows_path=args.phase25_dev_rows,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "phase25_dev_overlap": manifest["phase25_dev_exclusion"][
                    "candidate_overlap_by_identity_key"
                ],
                "partitions": {
                    name: {
                        key: details[key]
                        for key in ("field_rows", "documents", "families")
                    }
                    for name, details in manifest["partitions"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
