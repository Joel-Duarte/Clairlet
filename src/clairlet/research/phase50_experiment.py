"""Phase 50 frozen-data, matched-runner, and scoring contracts.

The CLI only verifies and freezes inputs. Model loading and training functions
are explicit APIs; importing this module never allocates model weights or runs
training. GPU use remains an external authorization gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

MIN_EVAL_FAMILIES = 20
TINY_FIT_SIZE = 32
PHASE50_TINY_FIT_SHA256 = "c9ae93a4420275550f297a60915bc673922f7ee5fcdfe39fc39f834a4600fc54"
PHASE50_TINY_FIT_TOKEN_ALIGNED_WITH_NEGATIVES_SHA256 = "7fc4e602a6b1acceabf588c296e787383b7595d5eba0faeebd4331baf679e60b"
PHASE50_PHASE27_TRAIN_ONLY_SHA256 = "76a156d794598a4d93b1976f0780cd5db09677437fbca45f22c506659ee5f809"
PHASE50_PHASE27_SCALAR_LIST_SHA256 = "36813ad6f05508b249b71f5904bbfff0536d9428faaafe68f73052c00471650a"
PHASE50_LIST_POOL_SHA256 = "acc06d247f5820c9ac938fe733b0a696a26ac615a949490faab4665e4163beab"
PHASE50_RIGHTS_REVIEW_SHA256 = "f10e17a79d23bd290e78053d4611f4462b532471049a5e1a9a98e1e24c82b03d"
PHASE46_VERIFIED_SHA256 = "9aefb9669a573bb678d568568e3c95722018a518c3d1cd1d2e76ec325b60783d"
PHASE50_HARD_NEGATIVE_SHA256 = "8974c4aa8733c87325a6599a9b6c67b7b4d6ea2f16bb0e0ae59437c216861537"


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def row_key(row: Mapping[str, Any]) -> str:
    for key in ("stable_id", "source_id", "id"):
        value = row.get(key)
        if value:
            return str(value)
    if row.get("record_id") and row.get("field_name"):
        return f"{row['record_id']}\x1f{row['field_name']}"
    if row.get("record_id"):
        return str(row["record_id"])
    raise ValueError("row requires a stable_id, source_id, or id")


def row_fingerprint(row: Mapping[str, Any]) -> str:
    return canonical_sha256(dict(row))


def rights_approved_ids(rights_manifest: Mapping[str, Any]) -> set[str]:
    """Accept only explicit approved IDs; never infer permission from a license."""
    entries = rights_manifest.get("rows", rights_manifest.get("entries"))
    if not isinstance(entries, list):
        raise ValueError("rights manifest must contain a rows or entries list")
    approved: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("rights entries must be objects")
        approved_status = entry.get("status") == "approved" or entry.get("rights_status") in {
            "qualified_with_conditions",
            "qualified_with_attribution",
            "qualified_with_source_conditions",
        } or (
            entry.get("evaluation_eligible") is False
            and entry.get("partition_role") == "train"
            and entry.get("prior_training_pool_membership") is True
            and entry.get("training_compatible") is True
            and entry.get("redistribution_allowed") is True
            and bool(entry.get("source_row_sha256"))
        )
        if entry.get("approved_for_training") is True or approved_status:
            key = entry.get("stable_id", entry.get("row_id", entry.get("source_id")))
            if not key and entry.get("record_id") and entry.get("field_name"):
                key = f"{entry['record_id']}\x1f{entry['field_name']}"
            if not key and entry.get("record_id"):
                key = str(entry["record_id"])
            if not key:
                raise ValueError("approved rights entry is missing a stable row ID")
            if entry.get("rights_status") == "qualified_with_conditions" and not isinstance(entry.get("license_artifact"), Mapping):
                raise ValueError(f"qualified row lacks pinned license artifact: {key}")
            if entry.get("rights_status") in {"qualified_with_attribution", "qualified_with_source_conditions"} and not entry.get("rights_basis_and_conditions"):
                raise ValueError(f"qualified row lacks rights basis and conditions: {key}")
            approved.add(str(key))
    return approved


def _family(row: Mapping[str, Any]) -> str:
    family = row.get("source_family")
    if not family:
        raise ValueError(f"row {row_key(row)!r} has no source_family")
    return str(family)


def _apply_phase50_training_readiness(manifest: dict[str, Any]) -> None:
    """Require both independent-family evaluation and qualified hard negatives."""
    family_gate = int(manifest.get("evaluation_family_count", 0)) >= MIN_EVAL_FAMILIES
    negative_gate = (
        manifest.get("hard_negative_token_mapping_preflight_passed") is True
        and manifest.get("ranking_calibrated_by_hard_negatives") is True
        and int(manifest.get("qualified_hard_negative_count", 0)) > 0
    )
    manifest["family_ci_gate_feasible"] = family_gate
    manifest["hard_negative_supervision_gate"] = negative_gate
    manifest["ready_to_train"] = family_gate and negative_gate
    manifest["training_blockers"] = [
        reason
        for reason, passed in (
            ("fewer than 20 independent test families", family_gate),
            ("hard-negative labels lack token-mapping/calibration qualification", negative_gate),
        )
        if not passed
    ]


def _split_families(families: Sequence[str]) -> dict[str, str]:
    """Assign 60/20/20 family groups through a stable hash ordering."""
    ranked = sorted(set(families), key=lambda x: (hashlib.sha256(x.encode()).hexdigest(), x))
    n = len(ranked)
    if n < 3:
        raise ValueError("at least 3 independent source families required for train/val/test")
    n_test = max(1, round(n * 0.2))
    n_val = max(1, round(n * 0.2))
    if n_test + n_val >= n:
        n_test, n_val = 1, 1
    assignment: dict[str, str] = {}
    for i, family in enumerate(ranked):
        if i < n_test:
            split = "test"
        elif i < n_test + n_val:
            split = "validation"
        else:
            split = "train"
        assignment[family] = split
    return assignment


def freeze_split(
    rows: Sequence[Mapping[str, Any]],
    rights_manifest: Mapping[str, Any],
    *,
    rights_manifest_sha256: str | None = None,
    prior_exposed_training_only: bool = False,
    tiny_fit_row_ids: Sequence[str] | None = None,
    tiny_fit_manifest_sha256: str | None = None,
    phase27_train_only_manifest_sha256: str | None = None,
    phase46_rights_review_sha256: str | None = None,
) -> dict[str, Any]:
    """Freeze approved row identities, exact row hashes, and family split.

    All rights-approved rows are recorded. Rows without an explicit approval
    are excluded. The family split is computed before any model outputs exist.
    """
    approved = rights_approved_ids(rights_manifest)
    indexed = {row_key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("input contains duplicate stable row IDs")
    unknown = approved.difference(indexed)
    if unknown:
        raise ValueError(f"rights manifest references unknown rows: {sorted(unknown)[:3]}")
    selected = [indexed[key] for key in sorted(approved)]
    if not selected:
        raise ValueError("no rights-approved rows")
    families = {_family(row) for row in selected}
    assignment = (
        {family: "train" for family in families}
        if prior_exposed_training_only
        else _split_families(sorted(families))
    )
    split_rows = {
        split: sorted(row_key(row) for row in selected if assignment[_family(row)] == split)
        for split in ("train", "validation", "test")
    }
    list_rows = [
        row
        for row in selected
        if row.get("field_type") == "list"
        and row.get("status") == "present"
        and isinstance(row.get("evidence"), list)
        and len(row["evidence"]) >= 1
    ]
    fit_candidates = sorted(list_rows, key=lambda r: (hashlib.sha256(row_key(r).encode()).hexdigest(), row_key(r)))
    if tiny_fit_row_ids is None:
        tiny_fit = [row_key(row) for row in fit_candidates if assignment[_family(row)] == "train"][:TINY_FIT_SIZE]
    else:
        tiny_fit = [str(key) for key in tiny_fit_row_ids]
        if len(tiny_fit) != TINY_FIT_SIZE or len(set(tiny_fit)) != TINY_FIT_SIZE:
            raise ValueError("frozen tiny-fit manifest must contain exactly 32 unique row IDs")
        indexed_rows = {row_key(row): row for row in selected}
        for key in tiny_fit:
            if key not in indexed_rows:
                raise ValueError(f"tiny-fit ID is not in approved reservoir: {key}")
            row = indexed_rows[key]
            if assignment[_family(row)] != "train" or row.get("field_type") != "list" or row.get("status") != "present":
                raise ValueError(f"tiny-fit ID violates frozen train/list/present requirement: {key}")
    manifest = {
        "schema": "clairlet.phase50.frozen-split.v1",
        "split_policy": "prior_exposed_train_only"
        if prior_exposed_training_only
        else "stable_sha256_family_rank_60_20_20",
        "frozen_before_training": True,
        "model_outputs_seen": False,
        "rights_manifest_sha256": rights_manifest_sha256 or canonical_sha256(rights_manifest),
        "approved_row_count": len(selected),
        "family_count": len(families),
        "family_to_split": assignment,
        "split_family_counts": dict(Counter(assignment.values())),
        "split_row_counts": {split: len(ids) for split, ids in split_rows.items()},
        "split_row_ids": split_rows,
        "row_sha256": {row_key(row): row_fingerprint(row) for row in selected},
        "tiny_fit_list_row_ids": tiny_fit,
        "tiny_fit_manifest_sha256": tiny_fit_manifest_sha256,
        "phase27_train_only_manifest_sha256": phase27_train_only_manifest_sha256,
        "phase46_rights_review_sha256": phase46_rights_review_sha256,
        "tiny_fit_required": TINY_FIT_SIZE,
        "tiny_fit_ready": len(tiny_fit) == TINY_FIT_SIZE,
        "minimum_eval_families_required": MIN_EVAL_FAMILIES,
        "evaluation_family_count": sum(v == "test" for v in assignment.values()),
        "family_ci_gate_feasible": sum(v == "test" for v in assignment.values()) >= MIN_EVAL_FAMILIES,
        "hard_negative_token_mapping_preflight_passed": False,
        "ranking_calibrated_by_hard_negatives": False,
        "ready_to_train": False,
        "evaluation_unavailable_reason": "all qualified rows are prior-exposed training sources"
        if prior_exposed_training_only
        else None,
        "qualified_hard_negative_count": sum(
            len(row.get("hard_negative_evidence", []))
            for row in selected
            if row.get("hard_negative_provenance")
        ),
        "unlabeled_candidates_are_negatives": False,
        "cohort_sha256": canonical_sha256(sorted((row_key(row), row_fingerprint(row)) for row in selected)),
    }
    _apply_phase50_training_readiness(manifest)
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def validate_frozen_split(manifest: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    if manifest.get("frozen_before_training") is not True or manifest.get("model_outputs_seen") is not False:
        raise ValueError("split must be frozen before model outputs")
    original_digest = manifest.get("manifest_sha256")
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if original_digest != canonical_sha256(unsigned):
        raise ValueError("frozen split manifest digest mismatch")
    if "phase46_list_pool_sha256" in manifest and manifest.get("tiny_fit_manifest_sha256") != (
        PHASE50_TINY_FIT_TOKEN_ALIGNED_WITH_NEGATIVES_SHA256
    ):
        raise ValueError("Phase50 split tiny-fit hash differs from canonical with-negatives manifest")
    gate_fields = (
        "family_ci_gate_feasible",
        "hard_negative_supervision_gate",
        "hard_negative_token_mapping_preflight_passed",
        "ranking_calibrated_by_hard_negatives",
        "ready_to_train",
        "training_blockers",
    )
    if any(field not in manifest for field in gate_fields):
        raise ValueError("frozen split predates Phase50 readiness gates; rerun freeze-phase50")
    hard_negative_gate = (
        manifest.get("hard_negative_token_mapping_preflight_passed") is True
        and manifest.get("ranking_calibrated_by_hard_negatives") is True
        and int(manifest.get("qualified_hard_negative_count", 0)) > 0
    )
    family_gate = int(manifest.get("evaluation_family_count", 0)) >= MIN_EVAL_FAMILIES
    if manifest.get("hard_negative_supervision_gate") is not hard_negative_gate:
        raise ValueError("frozen split hard-negative readiness gate is inconsistent")
    if manifest.get("family_ci_gate_feasible") is not family_gate:
        raise ValueError("frozen split family confidence gate is inconsistent")
    if manifest.get("ready_to_train") is not (family_gate and hard_negative_gate):
        raise ValueError("frozen split readiness must require both gates")
    indexed = {row_key(row): row for row in rows}
    for key, expected in manifest.get("row_sha256", {}).items():
        if key not in indexed or row_fingerprint(indexed[key]) != expected:
            raise ValueError(f"frozen row changed or missing: {key}")


@dataclass(frozen=True)
class FieldPrediction:
    """One field prediction; spans are exact half-open character offsets."""

    status: str
    spans: tuple[tuple[int, int], ...] = ()
    values: tuple[str, ...] = ()
    candidate_spans: tuple[tuple[int, int], ...] = ()
    complete: bool = True
    structural_valid: bool = True
    generated_tokens: int = 0
    unsupported: bool = False


def _gold_items(row: Mapping[str, Any]) -> tuple[str, ...]:
    value = row.get("value")
    if isinstance(value, list):
        return tuple(str(x) for x in value)
    if value is None:
        return ()
    return (str(value),)


def normalize_phase_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize Phase25/27 or Phase46 schemas without altering any gold label."""
    document = row.get("document", row.get("document_text"))
    if not isinstance(document, str):
        raise ValueError(f"row {row_key(row)!r} lacks source document text")
    raw_evidence = row.get("evidence", row.get("evidence_spans", []))
    evidence: list[list[int]] = []
    for item in raw_evidence if isinstance(raw_evidence, list) else []:
        if isinstance(item, Mapping):
            evidence.append([int(item["start"]), int(item["end"])])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            evidence.append([int(item[0]), int(item[1])])
        else:
            raise ValueError(f"malformed evidence for {row_key(row)!r}")
    return {
        "stable_id": row_key(row),
        "source_family": _family(row),
        "document": document,
        "field_type": row.get("field_type", row.get("type", "text")),
        "status": row.get("status", row.get("expected_status", row.get("observability_state", "unlabeled"))),
        "value": row.get("value", row.get("expected_value")),
        "evidence": evidence,
    }


def join_phase46_rights_rows(
    verified_rows: Sequence[Mapping[str, Any]],
    rights_rows: Sequence[Mapping[str, Any]],
    *,
    expected_manifest_sha256: str | None = None,
    actual_manifest_sha256: str | None = None,
    expected_phase46_source_sha256: str | None = None,
    require_tiny_fit_rows: bool = False,
    family_to_split: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Join frozen Phase46 rights metadata to source rows and fail closed.

    Labels and offsets must match the frozen source rows exactly. This function
    never constructs missing annotations or repairs offsets.
    """
    if expected_manifest_sha256 and actual_manifest_sha256 != expected_manifest_sha256:
        raise ValueError("Phase46 rights manifest hash differs from frozen expectation")
    indexed = {row_key(row): row for row in verified_rows}
    if len(indexed) != len(verified_rows):
        raise ValueError("Phase46 source rows contain duplicate stable IDs")
    joined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for metadata in rights_rows:
        key = row_key(metadata)
        if key in seen:
            raise ValueError(f"duplicate Phase46 rights entry: {key}")
        seen.add(key)
        rights_status = metadata.get("rights_status")
        if rights_status not in {
            "qualified_with_conditions",
            "qualified_with_attribution",
            "qualified_with_source_conditions",
        }:
            raise ValueError(f"Phase46 rights status is unresolved: {key}")
        if rights_status == "qualified_with_conditions" and not isinstance(metadata.get("license_artifact"), Mapping):
            raise ValueError(f"Phase46 license artifact missing: {key}")
        if rights_status != "qualified_with_conditions" and not metadata.get("rights_basis_and_conditions"):
            raise ValueError(f"Phase46 rights basis is missing: {key}")
        if require_tiny_fit_rows and metadata.get("split") != "train":
            raise ValueError(f"Phase46 row is not designated for training: {key}")
        value_count = int(metadata.get("value_count", 0))
        if metadata.get("field_type") != "list" or value_count < 0:
            raise ValueError(f"Phase46 rights row is not an explicit list: {key}")
        if require_tiny_fit_rows and (value_count < 2 or metadata.get("status") != "present"):
            raise ValueError(f"Phase46 tiny-fit row is not a multi-member list: {key}")
        if key not in indexed:
            raise ValueError(f"Phase46 rights row is absent from verified reservoir: {key}")
        source = indexed[key]
        checks = {
            "raw_sha256": "raw_sha256",
            "source_family": "source_family",
            "license": "license",
            "source_url": "source_url",
            "source_revision": "source_revision",
            "source_file_sha256": "source_file_sha256",
        }
        for manifest_key, source_key in checks.items():
            if metadata.get(manifest_key) != source.get(source_key):
                raise ValueError(f"Phase46 frozen {manifest_key} mismatch: {key}")
        if family_to_split is not None:
            expected_split = family_to_split.get(str(metadata["source_family"]))
            if expected_split is None or metadata.get("split") != expected_split:
                raise ValueError(f"Phase46 frozen family split mismatch: {key}")
        if expected_phase46_source_sha256 and metadata.get("phase46_reservoir_sha256") != expected_phase46_source_sha256:
            raise ValueError(f"Phase46 reservoir source hash mismatch: {key}")
        offsets = metadata.get("evidence_offsets")
        source_offsets = source.get("evidence")
        if offsets != source_offsets:
            raise ValueError(f"Phase46 evidence offsets differ from frozen source: {key}")
        if len(offsets) != value_count:
            raise ValueError(f"Phase46 list cardinality mismatch: {key}")
        source_value = source.get("value")
        if metadata.get("status") == "present":
            if not isinstance(source_value, list) or len(source_value) != value_count:
                raise ValueError(f"Phase46 present list cardinality mismatch: {key}")
        elif metadata.get("status") in {"missing", "not_stated"}:
            if value_count != 0 or source_value is not None:
                raise ValueError(f"Phase46 missing label contains a positive target: {key}")
        else:
            raise ValueError(f"Phase46 list status is not qualified: {key}")
        joined.append(dict(source))
    return joined


def qualify_explicit_hard_negatives(
    verified_rows: Sequence[Mapping[str, Any]],
    tiny_fit_rows: Sequence[Mapping[str, Any]],
    hard_negative_rows: Sequence[Mapping[str, Any]],
    *,
    actual_manifest_sha256: str,
) -> dict[str, list[dict[str, Any]]]:
    """Validate only the provenance-backed sibling-role negatives in the frozen file."""
    if actual_manifest_sha256 != PHASE50_HARD_NEGATIVE_SHA256:
        raise ValueError("Phase50 hard-negative manifest hash differs from frozen expectation")
    verified = {row_key(row): row for row in verified_rows}
    target_metadata = {row_key(row): row for row in tiny_fit_rows}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in hard_negative_rows:
        target_id = str(candidate.get("target_stable_id", ""))
        sibling_id = str(candidate.get("sibling_stable_id", ""))
        if target_id not in target_metadata or target_id not in verified or sibling_id not in verified:
            raise ValueError("hard-negative target/sibling is outside frozen verified rows")
        target_meta = target_metadata[target_id]
        target = verified[target_id]
        sibling = verified[sibling_id]
        if candidate.get("target_field_name") != target_meta.get("field_name"):
            raise ValueError(f"hard-negative target role mismatch: {target_id}")
        if candidate.get("target_source_family") != target_meta.get("source_family"):
            raise ValueError(f"hard-negative target family mismatch: {target_id}")
        start, end = map(int, candidate.get("candidate_span", ()))
        document = str(target.get("document", ""))
        if start < 0 or end <= start or end > len(document):
            raise ValueError(f"hard-negative span outside source: {target_id}")
        text = document[start:end]
        if hashlib.sha256(document.encode()).hexdigest() != candidate.get("document_sha256"):
            raise ValueError(f"hard-negative document digest mismatch: {target_id}")
        if hashlib.sha256(text.encode()).hexdigest() != candidate.get("candidate_span_sha256"):
            raise ValueError(f"hard-negative span digest mismatch: {target_id}")
        if sibling.get("document") != document or sibling.get("source_file_sha256") != candidate.get("source_file_sha256"):
            raise ValueError(f"hard-negative sibling source mismatch: {sibling_id}")
        if sibling.get("field_name") != candidate.get("sibling_field_name"):
            raise ValueError(f"hard-negative sibling role mismatch: {sibling_id}")
        if sibling.get("field_name") == target.get("field_name"):
            raise ValueError(f"hard-negative role is not distinct: {target_id}")
        if candidate.get("sibling_field_type") != sibling.get("field_type"):
            raise ValueError(f"hard-negative sibling field type mismatch: {sibling_id}")
        sibling_spans = {
            (int(span[0]), int(span[1]))
            for span in sibling.get("evidence", [])
            if isinstance(span, (list, tuple)) and len(span) == 2
        }
        if (start, end) not in sibling_spans:
            raise ValueError(f"hard-negative span lacks sibling evidence: {sibling_id}")
        target_spans = {(int(span[0]), int(span[1])) for span in target.get("evidence", [])}
        if (start, end) in target_spans or any(start < g_end and g_start < end for g_start, g_end in target_spans):
            raise ValueError(f"hard-negative overlaps a gold target span: {target_id}")
        target_values = target.get("value", [])
        if not isinstance(target_values, list) or text in {str(value) for value in target_values}:
            raise ValueError(f"hard-negative equals a gold value or target is not a list: {target_id}")
        if candidate.get("equal_to_gold_value_excluded") is not False or candidate.get("overlap_with_gold_excluded") is not False:
            raise ValueError(f"hard-negative exclusion flags are not explicit: {target_id}")
        if candidate.get("evidence_is_upstream_or_authored_label") is not True:
            raise ValueError(f"hard-negative lacks annotated sibling evidence: {sibling_id}")
        role_basis = str(candidate.get("role_incompatibility_basis", "")).strip()
        if not role_basis:
            raise ValueError(f"hard-negative lacks role incompatibility basis: {target_id}")
        grouped[target_id].append({
            "span": [start, end],
            "provenance": f"{sibling_id}:{candidate['sibling_field_name']}:{role_basis}",
            "sibling_stable_id": sibling_id,
        })
    total = sum(len(items) for items in grouped.values())
    if total != 15 or len(grouped) != 6:
        raise ValueError(f"hard-negative manifest composition changed: {total} spans across {len(grouped)} targets")
    return grouped


def apply_tiny_fit_training_offsets(
    joined_rows: Sequence[Mapping[str, Any]],
    tiny_fit_metadata: Sequence[Mapping[str, Any]],
    hard_negatives_by_target: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Apply only explicit, verified whitespace-edge offsets from the tiny-fit lock."""
    by_id = {row_key(row): row for row in joined_rows}
    result = []
    for metadata in tiny_fit_metadata:
        key = row_key(metadata)
        source = by_id.get(key)
        if source is None:
            raise ValueError(f"tiny-fit source row is not joined: {key}")
        original = [[int(a), int(b)] for a, b in source.get("evidence", [])]
        if original != metadata.get("original_evidence_offsets", metadata.get("evidence_offsets")):
            raise ValueError(f"tiny-fit original evidence changed: {key}")
        training_offsets = metadata.get("training_evidence_offsets", original)
        if len(training_offsets) != len(original):
            raise ValueError(f"tiny-fit training evidence count changed: {key}")
        for source_span, train_span in zip(original, training_offsets):
            expected = whitespace_only_trim(str(source["document"]), tuple(source_span))
            if [expected[0], expected[1]] != [int(train_span[0]), int(train_span[1])]:
                raise ValueError(f"tiny-fit changed a non-whitespace evidence boundary: {key}")
        training_row = dict(source)
        training_row["evidence"] = [[int(a), int(b)] for a, b in training_offsets]
        negatives = (hard_negatives_by_target or {}).get(key, ())
        training_row["hard_negative_evidence"] = [list(map(int, item["span"])) for item in negatives]
        if negatives:
            training_row["hard_negative_provenance"] = "phase50 sibling-role manifest sha256; " + "; ".join(
                str(item["provenance"]) for item in negatives
            )
        result.append(training_row)
    return result


def join_phase27_prior_rows(
    source_rows: Sequence[Mapping[str, Any]],
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    manifest_sha256: str,
) -> list[dict[str, Any]]:
    """Rehydrate Phase27 rows; return only scalar lists representable by native spans.

    Every manifest row is validated and retained as prior-exposed metadata. Nested
    object lists or cardinality/evidence mismatches are excluded from both matched
    arms because this native contract cannot preserve their grouping.
    """
    if manifest_sha256 != PHASE50_PHASE27_TRAIN_ONLY_SHA256:
        raise ValueError("Phase27 prior-train-only manifest hash differs from frozen expectation")
    by_record = {str(row.get("record_id")): row for row in source_rows if row.get("record_id")}
    if len(by_record) != sum(bool(row.get("record_id")) for row in source_rows):
        raise ValueError("Phase25 source rows contain duplicate record IDs")
    joined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for metadata in manifest_rows:
        if metadata.get("evaluation_eligible") is not False or metadata.get("partition_role") != "train":
            raise ValueError("Phase27 row is not explicitly evaluation-ineligible train data")
        if metadata.get("prior_training_pool_membership") is not True:
            raise ValueError("Phase27 row lacks prior training-pool provenance")
        if metadata.get("training_compatible") is not True or metadata.get("redistribution_allowed") is not True:
            raise ValueError("Phase27 row lacks explicit training/redistribution eligibility")
        key = row_key(metadata)
        if key in seen:
            raise ValueError(f"duplicate Phase27 row: {key}")
        seen.add(key)
        record_id = str(metadata.get("record_id", ""))
        if record_id not in by_record:
            raise ValueError(f"Phase27 source row is unavailable: {key}")
        source = by_record[record_id]
        if source.get("partition_role") != "train" or source.get("training_compatible") is not True:
            raise ValueError(f"Phase27 source record is not a training row: {key}")
        if source.get("source_family") != metadata.get("source_family"):
            raise ValueError(f"Phase27 family identity mismatch: {key}")
        if source.get("source_license") != metadata.get("source_license"):
            raise ValueError(f"Phase27 source license mismatch: {key}")
        if source.get("expected_status") != metadata.get("status"):
            raise ValueError(f"Phase27 status mismatch: {key}")
        source_evidence = source.get("evidence_spans", [])
        metadata_evidence = metadata.get("evidence_offsets", [])
        normalized = [
            [int(item["start"]), int(item["end"])] if isinstance(item, Mapping) else [int(item[0]), int(item[1])]
            for item in source_evidence
        ]
        expected = [[int(item["start"]), int(item["end"])] for item in metadata_evidence]
        if normalized != expected:
            raise ValueError(f"Phase27 source evidence mismatch: {key}")
        if source.get("prompt") is None or source.get("completion") is None:
            raise ValueError(f"Phase27 source prompt/completion missing: {key}")
        value = source.get("expected_value")
        item_spec = source.get("field_spec", {}).get("items") if isinstance(source.get("field_spec"), Mapping) else None
        scalar_item_type = isinstance(item_spec, str) or (
            isinstance(item_spec, Mapping) and item_spec.get("type") in {"text", "string", "number", "integer", "date"}
        )
        if (
            source.get("field_type") == "list"
            and isinstance(value, list)
            and all(not isinstance(item, (dict, list)) for item in value)
            and len(value) == len(normalized)
            and int(metadata.get("value_count", -1)) == len(value)
            and scalar_item_type
        ):
            joined.append(dict(source))
    if len(manifest_rows) != 199:
        raise ValueError(f"Phase27 prior-qualified list manifest count changed: expected 199, got {len(manifest_rows)}")
    return joined


def build_frozen_phase50_manifest(
    verified_rows: Sequence[Mapping[str, Any]],
    list_pool_rows: Sequence[Mapping[str, Any]],
    tiny_fit_rows: Sequence[Mapping[str, Any]],
    *,
    list_pool_sha256: str,
    tiny_fit_sha256: str,
    rights_review_sha256: str,
    phase27_train_only_sha256: str,
    phase27_scalar_train_only_sha256: str,
    hard_negative_sha256: str,
    verified_sha256: str,
    phase27_train_only_rows: Sequence[Mapping[str, Any]],
    phase27_scalar_train_only_rows: Sequence[Mapping[str, Any]],
    phase27_source_rows: Sequence[Mapping[str, Any]],
    hard_negative_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Revalidate all frozen inputs and emit the family-heldout split manifest."""
    tinyfit_v2 = bool(tiny_fit_rows) and all(
        "training_evidence_offsets" in row and "training_token_spans" in row for row in tiny_fit_rows
    )
    for label, actual, expected in (
        ("Phase46 list pool", list_pool_sha256, PHASE50_LIST_POOL_SHA256),
        ("Phase46 rights review", rights_review_sha256, PHASE50_RIGHTS_REVIEW_SHA256),
        ("Phase27 train-only", phase27_train_only_sha256, PHASE50_PHASE27_TRAIN_ONLY_SHA256),
        ("Phase27 scalar shared subset", phase27_scalar_train_only_sha256, PHASE50_PHASE27_SCALAR_LIST_SHA256),
        ("Phase50 hard negatives", hard_negative_sha256, PHASE50_HARD_NEGATIVE_SHA256),
        ("Phase46 verified reservoir", verified_sha256, PHASE46_VERIFIED_SHA256),
    ):
        if actual != expected:
            raise ValueError(f"{label} SHA-256 differs from frozen expectation")
    if not tinyfit_v2 and tiny_fit_sha256 != PHASE50_TINY_FIT_SHA256:
        raise ValueError("Phase50 tiny-fit32 SHA-256 differs from original frozen selection")
    if tinyfit_v2 and tiny_fit_sha256 != PHASE50_TINY_FIT_TOKEN_ALIGNED_WITH_NEGATIVES_SHA256:
        raise ValueError("Phase50 token-aligned tiny-fit32 must use the frozen with-negatives manifest")
    if tinyfit_v2 and any(
        row.get("tokenizer_revision") != "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
        or row.get("tokenizer_model_id") != "Qwen/Qwen3.5-0.8B-Base"
        for row in tiny_fit_rows
    ):
        raise ValueError("token-aligned tiny-fit rows use an unexpected tokenizer identity")
    family_to_split = _split_families(
        sorted({str(row.get("source_family")) for row in list_pool_rows})
    )
    expected_split = {
        "scikit-learn": "test",
        "networkx": "test",
        "us_national_weather_service_alerts": "validation",
        "pandas": "validation",
        "scipy": "train",
        "astropy": "train",
        "german_ler": "train",
        "scikit-image": "train",
    }
    if family_to_split != expected_split:
        raise ValueError(f"Phase50 deterministic split differs from locked family assignment: {family_to_split}")
    joined_pool = join_phase46_rights_rows(
        verified_rows,
        list_pool_rows,
        expected_manifest_sha256=PHASE50_LIST_POOL_SHA256,
        actual_manifest_sha256=list_pool_sha256,
        expected_phase46_source_sha256=PHASE46_VERIFIED_SHA256,
        family_to_split=family_to_split,
    )
    joined_tiny = join_phase46_rights_rows(
        verified_rows,
        tiny_fit_rows,
        expected_manifest_sha256=tiny_fit_sha256,
        actual_manifest_sha256=tiny_fit_sha256,
        expected_phase46_source_sha256=PHASE46_VERIFIED_SHA256,
        require_tiny_fit_rows=True,
        family_to_split=family_to_split,
    )
    tiny_ids = [row_key(row) for row in joined_tiny]
    approved_ids = {row_key(row) for row in joined_pool}
    if not set(tiny_ids).issubset(approved_ids):
        raise ValueError("tiny-fit rows are absent from qualified full pool")
    hard_negative_map = qualify_explicit_hard_negatives(
        verified_rows,
        tiny_fit_rows,
        hard_negative_rows,
        actual_manifest_sha256=hard_negative_sha256,
    )
    joined_phase27 = join_phase27_prior_rows(
        phase27_source_rows, phase27_train_only_rows, manifest_sha256=phase27_train_only_sha256
    )
    filtered_ids = {str(row.get("record_id", row_key(row))) for row in phase27_scalar_train_only_rows}
    joined_ids = {str(row.get("record_id")) for row in joined_phase27}
    if len(phase27_scalar_train_only_rows) != 114 or filtered_ids != joined_ids:
        raise ValueError("Phase27 scalar manifest IDs differ from independently verified shared subset")
    full_meta_by_id = {str(row.get("record_id", row_key(row))): row for row in phase27_train_only_rows}
    for row in phase27_scalar_train_only_rows:
        record_id = str(row.get("record_id", row_key(row)))
        source_meta = full_meta_by_id.get(record_id)
        if source_meta is None or any(
            row.get(field) != source_meta.get(field)
            for field in ("source_row_sha256", "source_family", "source_license", "evidence_offsets", "value_count")
        ):
            raise ValueError(f"Phase27 scalar subset metadata mismatch: {record_id}")
    phase27_meta = {str(row["record_id"]): row for row in phase27_train_only_rows}
    phase27_ids = [row_key(row) for row in joined_phase27]
    phase27_hashes = {
        row_key(row): str(phase27_meta[str(row["record_id"])]["source_row_sha256"])
        for row in joined_phase27
    }
    manifest = freeze_split(
        joined_pool,
        {"rows": list_pool_rows},
        rights_manifest_sha256=list_pool_sha256,
        tiny_fit_row_ids=tiny_ids,
        tiny_fit_manifest_sha256=tiny_fit_sha256,
        phase27_train_only_manifest_sha256=phase27_train_only_sha256,
        phase46_rights_review_sha256=rights_review_sha256,
    )
    manifest["phase46_verified_sha256"] = verified_sha256
    manifest["phase46_list_pool_sha256"] = list_pool_sha256
    manifest["right_qualified_train_only_phase27"] = True
    manifest["phase27_eval_eligible"] = False
    manifest["phase27_train_only_row_ids"] = sorted(phase27_ids)
    manifest["phase27_source_row_sha256"] = phase27_hashes
    manifest["phase27_manifest_row_count"] = len(phase27_train_only_rows)
    manifest["phase27_scalar_shared_manifest_sha256"] = phase27_scalar_train_only_sha256
    manifest["phase27_native_scalar_rows"] = len(phase27_ids)
    manifest["phase27_unsupported_grouped_or_misaligned_rows"] = len(phase27_train_only_rows) - len(phase27_ids)
    manifest["ranking_calibrated_by_hard_negatives"] = False
    manifest["qualified_hard_negative_count"] = 0
    manifest["unlabeled_candidates_are_negatives"] = False
    manifest["hard_negative_manifest_sha256"] = hard_negative_sha256
    manifest["qualified_hard_negative_count"] = sum(len(items) for items in hard_negative_map.values())
    manifest["hard_negative_target_row_count"] = len(hard_negative_map)
    manifest["hard_negative_target_ids"] = sorted(hard_negative_map)
    manifest["hard_negative_coverage_fraction"] = len(hard_negative_map) / TINY_FIT_SIZE
    manifest["hard_negative_token_mapping_preflight_required"] = True
    manifest["hard_negative_loss_enabled"] = False
    manifest["ranking_calibrated_by_hard_negatives"] = False
    manifest["hard_negative_token_mapping_preflight_passed"] = False
    _apply_phase50_training_readiness(manifest)
    manifest["combined_train_only_row_count"] = len(manifest["split_row_ids"]["train"]) + len(phase27_ids)
    manifest["combined_train_only_identity_sha256"] = canonical_sha256(
        sorted(manifest["split_row_ids"]["train"] + phase27_ids)
    )
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = canonical_sha256(unsigned)
    return manifest


def _gold_spans(row: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    evidence = row.get("evidence", [])
    if not isinstance(evidence, list):
        return ()
    spans: list[tuple[int, int]] = []
    for item in evidence:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"malformed gold evidence for {row_key(row)}")
        start, end = int(item[0]), int(item[1])
        if start < 0 or end <= start or end > len(str(row.get("document", ""))):
            raise ValueError(f"invalid gold span for {row_key(row)}")
        spans.append((start, end))
    return tuple(spans)


def score_predictions(
    rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, FieldPrediction],
) -> dict[str, Any]:
    """Score exact lists, member overlap, candidate reach, and single fields."""
    list_total = list_exact = list_member_tp = 0
    list_gold_members = list_pred_members = candidate_gold = candidate_total = 0
    single_total = single_exact = 0
    missing_tp = missing_fp = missing_fn = 0
    structural_valid = structural_total = unsupported = 0
    generated_tokens = 0
    per_row: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row_key(row)
        pred = predictions.get(key)
        if pred is None:
            pred = FieldPrediction(status="unavailable", complete=False, structural_valid=False, unsupported=True)
        kind = str(row.get("field_type", "text"))
        status = str(row.get("status", "unlabeled"))
        gold_values = _gold_items(row)
        gold_spans = _gold_spans(row)
        predicted_values = tuple(pred.values)
        pred_spans = tuple(pred.spans)
        is_missing = status in {"missing", "not_stated"}
        exact = False
        if kind == "list":
            list_total += 1
            exact = status == "present" and pred.status == "present" and pred.complete and predicted_values == gold_values
            list_exact += int(exact)
            gold_set = Counter(zip(gold_spans, gold_values))
            pred_set = Counter(zip(pred_spans, predicted_values))
            matched = sum((gold_set & pred_set).values())
            list_member_tp += matched
            list_gold_members += len(gold_values)
            list_pred_members += len(predicted_values)
            candidate_set = set(pred.candidate_spans)
            candidate_gold += sum(span in candidate_set for span in gold_spans)
            candidate_total += len(gold_spans)
        else:
            single_total += 1
            exact = status == "present" and pred.status == "present" and pred.complete and predicted_values == gold_values
            single_exact += int(exact)
        if is_missing:
            predicted_missing = pred.status in {"missing", "not_stated"}
            missing_tp += int(predicted_missing)
            missing_fp += int(not predicted_missing)
        elif status == "present":
            missing_fn += int(pred.status in {"missing", "not_stated"})
        structural_total += 1
        structural_valid += int(pred.structural_valid)
        unsupported += int(pred.unsupported)
        generated_tokens += int(pred.generated_tokens)
        per_row[key] = {
            "source_family": _family(row),
            "field_type": kind,
            "is_list": kind == "list",
            "exact": exact,
            "list_exact": exact if kind == "list" else None,
            "single_exact": exact if kind != "list" else None,
            "member_tp": sum((Counter(zip(gold_spans, gold_values)) & Counter(zip(pred_spans, predicted_values))).values()) if kind == "list" else 0,
            "gold_members": len(gold_values) if kind == "list" else 0,
        }
    p = list_member_tp / list_pred_members if list_pred_members else 0.0
    r = list_member_tp / list_gold_members if list_gold_members else 0.0
    candidate_recall = candidate_gold / candidate_total if candidate_total else None
    return {
        "rows": len(rows),
        "list_rows": list_total,
        "list_exact_count": list_exact,
        "list_exact_rate": list_exact / list_total if list_total else None,
        "list_member_precision": p,
        "list_member_recall": r,
        "list_member_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "list_member_tp": list_member_tp,
        "list_gold_members": list_gold_members,
        "list_pred_members": list_pred_members,
        "candidate_recall": candidate_recall,
        "single_span_rows": single_total,
        "single_span_accuracy": single_exact / single_total if single_total else None,
        "missing_precision": missing_tp / (missing_tp + missing_fp) if missing_tp + missing_fp else None,
        "missing_recall": missing_tp / (missing_tp + missing_fn) if missing_tp + missing_fn else None,
        "structural_validity": structural_valid / structural_total if structural_total else None,
        "unsupported_count": unsupported,
        "generated_tokens": generated_tokens,
        "per_row": per_row,
    }


def native_predictions(
    rows: Sequence[Any], native_outputs: Mapping[str, Any]
) -> dict[str, FieldPrediction]:
    """Adapt native module predictions to the common exact-span scorer."""
    converted: dict[str, FieldPrediction] = {}
    for row in rows:
        key = str(row.row_id) if hasattr(row, "row_id") else row_key(row)
        output = native_outputs.get(key)
        if output is None:
            continue
        spans = tuple((int(span.start), int(span.end)) for span in output.spans)
        raw_value = output.value
        values = tuple(str(value) for value in raw_value) if isinstance(raw_value, list) else (() if raw_value is None else (str(raw_value),))
        converted[key] = FieldPrediction(
            status=str(output.status),
            spans=spans,
            values=values,
            candidate_spans=tuple(getattr(output, "candidate_spans", ())),
            complete=bool(output.complete),
            structural_valid=bool(output.status != "invalid"),
            generated_tokens=0,
            unsupported=bool(output.status == "unsupported"),
        )
    return converted


def candidate_recall_from_offsets(
    rows: Sequence[Mapping[str, Any]],
    offsets_by_id: Mapping[str, Sequence[tuple[int, int]]],
    *,
    max_span_tokens: int,
) -> dict[str, Any]:
    """Measure strict gold-span reachability before ranking/cardinality."""
    total = reachable = rejected_boundary = rejected_length = 0
    per_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    from clairlet.research.phase50_native_extraction import character_span_to_token_span

    for row in rows:
        if row.get("field_type") != "list" or row.get("status") != "present":
            continue
        key = row_key(row)
        if key not in offsets_by_id:
            raise ValueError(f"missing tokenizer offsets for {key}")
        offsets = offsets_by_id[key]
        for start, end in _gold_spans(row):
            total += 1
            family = _family(row)
            per_family[family][1] += 1
            try:
                first, past_last = character_span_to_token_span(start, end, offsets, str(row["document"]))
            except ValueError:
                rejected_boundary += 1
                continue
            if past_last - first > max_span_tokens:
                rejected_length += 1
                continue
            reachable += 1
            per_family[family][0] += 1
    return {
        "gold_list_members": total,
        "reachable_members": reachable,
        "candidate_recall": reachable / total if total else None,
        "rejected_boundary": rejected_boundary,
        "rejected_max_span_length": rejected_length,
        "family_member_counts": {family: {"reachable": values[0], "total": values[1]} for family, values in sorted(per_family.items())},
    }


def paired_arm_deltas(
    rows: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, FieldPrediction],
    intervention: Mapping[str, FieldPrediction],
) -> dict[str, Any]:
    a = score_predictions(rows, baseline)
    b = score_predictions(rows, intervention)

    def rate_delta(numerator: str, denominator: str) -> float | None:
        before_denom = a[denominator]
        after_denom = b[denominator]
        before = a[numerator] / before_denom if before_denom else None
        after = b[numerator] / after_denom if after_denom else None
        return None if before is None or after is None else after - before

    return {
        "list_exact_delta": (b["list_exact_rate"] - a["list_exact_rate"])
        if a["list_exact_rate"] is not None and b["list_exact_rate"] is not None
        else None,
        "single_span_delta": (b["single_span_accuracy"] - a["single_span_accuracy"])
        if a["single_span_accuracy"] is not None and b["single_span_accuracy"] is not None
        else None,
        "member_recall_delta": rate_delta("list_member_tp", "list_gold_members"),
        "baseline": a,
        "intervention": b,
    }


def tiny_fit_gate(
    *,
    exact_ordered_lists: int,
    examples: int = TINY_FIT_SIZE,
    all_member_spans_exact: bool,
    all_cardinalities_exact: bool,
    all_assemblies_valid: bool,
    finite_head_gradients: bool,
    nonzero_head_gradients: bool,
    finite_adapter_gradients: bool,
    nonzero_adapter_gradients: bool,
) -> dict[str, Any]:
    """Apply the predeclared 31/32 fit and gradient reachability gate."""
    checks = {
        "example_count": examples == TINY_FIT_SIZE,
        "exact_ordered_lists": examples == TINY_FIT_SIZE and exact_ordered_lists >= 31,
        "exact_member_spans": all_member_spans_exact,
        "exact_cardinality": all_cardinalities_exact,
        "valid_assembly": all_assemblies_valid,
        "finite_head_gradients": finite_head_gradients,
        "nonzero_head_gradients": nonzero_head_gradients,
        "finite_adapter_gradients": finite_adapter_gradients,
        "nonzero_adapter_gradients": nonzero_adapter_gradients,
    }
    return {"checks": checks, "all_pass": all(checks.values())}


@dataclass(frozen=True)
class NativeTrainingExample:
    row_id: str
    family: str
    document: str
    query: str
    value_type: str
    is_list: bool
    status: str
    values: tuple[str, ...]
    evidence: tuple[tuple[int, int], ...]
    negative_evidence: tuple[tuple[int, int], ...] = ()
    negative_provenance: str | None = None
    prompt: str | None = None
    completion: str | None = None


def native_training_example(
    row: Mapping[str, Any],
    *,
    approved_row_ids: set[str],
    allowed_families: set[str],
) -> NativeTrainingExample:
    """Normalize a Phase25/27 source row after explicit row-level approval.

    Legacy redistribution fields are necessary but insufficient: the caller
    must also supply an external row-level rights decision ID.
    """
    key = row_key(row)
    row_aliases = {key}
    if row.get("record_id"):
        row_aliases.add(str(row["record_id"]))
    if not row_aliases.intersection(approved_row_ids):
        raise ValueError(f"row lacks explicit training-rights approval: {key}")
    phase46_row = "document" in row and "evidence" in row
    if not phase46_row and (row.get("partition_role") != "train" or row.get("training_compatible") is not True):
        raise ValueError(f"row is not marked for training: {key}")
    if not (row.get("source_license") or row.get("license")) or not row.get("source_family"):
        raise ValueError(f"row lacks source license or family: {key}")
    if row.get("source_family") not in allowed_families:
        raise ValueError(f"row family is outside frozen training split: {key}")
    if not phase46_row and (row.get("redistribution_allowed") is not True or row.get("commercial_allowed") is not True):
        raise ValueError(f"row lacks qualified redistribution/commercial fields: {key}")
    if phase46_row and not (row.get("source_file_sha256") or row.get("source_sha256")):
        raise ValueError(f"Phase46 row lacks source artifact hash: {key}")
    document = row.get("document_text", row.get("document"))
    query = row.get("field_instructions", row.get("query"))
    if not isinstance(document, str) or not document or not isinstance(query, str) or not query:
        raise ValueError(f"row lacks raw document or field query: {key}")
    value_type = str(row.get("field_type", row.get("type", "text")))
    status = str(row.get("status", row.get("expected_status", row.get("observability_state", ""))))
    raw_value = row.get("value", row.get("expected_value"))
    if status not in {"present", "missing", "not_stated"}:
        raise ValueError(f"row status is not explicit supervised present/missing: {key}")
    if status == "present":
        if raw_value is None:
            raise ValueError(f"present row has no target value: {key}")
        values = tuple(str(value) for value in raw_value) if isinstance(raw_value, list) else (str(raw_value),)
    else:
        values = ()
    raw_evidence = row.get("evidence", row.get("evidence_spans", []))
    spans: list[tuple[int, int]] = []
    if not isinstance(raw_evidence, list):
        raise ValueError(f"evidence must be a list: {key}")
    for item in raw_evidence:
        if isinstance(item, Mapping):
            start, end = item.get("start"), item.get("end")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = item
        else:
            raise ValueError(f"malformed evidence span: {key}")
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            raise ValueError(f"evidence boundaries must be integer character offsets: {key}")
        if start < 0 or end <= start or end > len(document):
            raise ValueError(f"evidence boundaries outside source: {key}")
        spans.append((start, end))
    if status == "present" and len(spans) != len(values):
        raise ValueError(f"present value/evidence cardinality differs: {key}")
    if status != "present" and spans:
        raise ValueError(f"missing rows cannot contain positive evidence: {key}")
    raw_negative = row.get("hard_negative_evidence", [])
    if not isinstance(raw_negative, list):
        raise ValueError(f"hard-negative evidence must be a list: {key}")
    negative_spans = []
    for item in raw_negative:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"malformed hard-negative span: {key}")
        start, end = int(item[0]), int(item[1])
        if start < 0 or end <= start or end > len(document):
            raise ValueError(f"hard-negative span outside source: {key}")
        if (start, end) in spans:
            raise ValueError(f"hard-negative span overlaps a positive span: {key}")
        negative_spans.append((start, end))
    negative_provenance = row.get("hard_negative_provenance")
    if negative_spans and not negative_provenance:
        raise ValueError(f"hard-negative rows require provenance: {key}")
    return NativeTrainingExample(
        row_id=key,
        family=str(row["source_family"]),
        document=document,
        query=query,
        value_type=value_type,
        is_list=value_type == "list",
        status=status,
        values=values,
        evidence=tuple(spans),
        negative_evidence=tuple(negative_spans),
        negative_provenance=str(negative_provenance) if negative_provenance else None,
        prompt=str(row["prompt"]) if isinstance(row.get("prompt"), str) else None,
        completion=str(row["completion"]) if isinstance(row.get("completion"), str) else None,
    )


def group_native_examples(
    examples: Sequence[NativeTrainingExample],
) -> list[list[NativeTrainingExample]]:
    """Group field examples by exact document while preserving row identity."""
    grouped: dict[tuple[str, str], list[NativeTrainingExample]] = defaultdict(list)
    for example in examples:
        grouped[(example.family, canonical_sha256(example.document))].append(example)
    return [grouped[key] for key in sorted(grouped)]


def whitespace_only_trim(document: str, span: tuple[int, int]) -> tuple[int, int]:
    """Trim only leading/trailing whitespace; preserve every nonspace boundary."""
    start, end = span
    while start < end and document[start].isspace():
        start += 1
    while end > start and document[end - 1].isspace():
        end -= 1
    if start >= end:
        raise ValueError("evidence span contains no non-whitespace source characters")
    return start, end


def audit_native_tokenizer(
    examples: Sequence[NativeTrainingExample],
    tokenizer: Any,
    *,
    max_span_tokens: int = 64,
) -> dict[str, Any]:
    """CPU audit exact offsets or whitespace-only edges; never snap nonspace text."""
    from clairlet.research.phase50_native_extraction import character_span_to_token_span

    checked_rows = checked_spans = exact_spans = trimmed_spans = 0
    hard_negative_spans = hard_negative_exact = 0
    hard_negative_rejected: dict[str, list[str]] = defaultdict(list)
    rejected: dict[str, list[str]] = defaultdict(list)
    family_spans: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for group in group_native_examples(examples):
        document = group[0].document
        encoded = tokenizer(document, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
        offsets = tuple((int(a), int(b)) for a, b in encoded["offset_mapping"])
        for example in group:
            checked_rows += 1
            if len(example.evidence) != len(example.values):
                rejected["value_evidence_count_mismatch"].append(example.row_id)
            for index, (original_start, original_end) in enumerate(example.evidence):
                checked_spans += 1
                family_spans[example.family][1] += 1
                start, end = original_start, original_end
                whitespace_trimmed = False
                try:
                    token_start, token_end = character_span_to_token_span(start, end, offsets, document)
                except ValueError:
                    try:
                        start, end = whitespace_only_trim(document, (start, end))
                        token_start, token_end = character_span_to_token_span(start, end, offsets, document)
                        whitespace_trimmed = (start, end) != (original_start, original_end)
                    except ValueError:
                        rejected["misaligned_or_unrepresentable_after_whitespace_trim"].append(example.row_id)
                        continue
                if token_end - token_start > max_span_tokens:
                    rejected["over_max_span_tokens"].append(example.row_id)
                    continue
                if index < len(example.values) and document[start:end] != example.values[index]:
                    rejected["source_surface_value_mismatch"].append(example.row_id)
                exact_spans += 1
                trimmed_spans += int(whitespace_trimmed)
                family_spans[example.family][0] += 1
            if example.status != "present" and (example.evidence or example.values):
                rejected["invalid_missing_supervision"].append(example.row_id)
            if example.negative_evidence and not example.negative_provenance:
                hard_negative_rejected["missing_provenance"].append(example.row_id)
                continue
            for start, end in example.negative_evidence:
                hard_negative_spans += 1
                try:
                    token_start, token_end = character_span_to_token_span(start, end, offsets, document)
                except ValueError:
                    hard_negative_rejected["misaligned"] .append(example.row_id)
                    continue
                if token_end - token_start > max_span_tokens:
                    hard_negative_rejected["over_max_span_tokens"].append(example.row_id)
                    continue
                hard_negative_exact += 1
    return {
        "rows_checked": checked_rows,
        "gold_spans_checked": checked_spans,
        "representable_token_spans": exact_spans,
        "original_boundary_exact_spans": exact_spans - trimmed_spans,
        "whitespace_edge_trimmed_spans": trimmed_spans,
        "boundary_policy": "exact offsets or leading/trailing whitespace trim only; no nonspace snapping",
        "strict_boundary_recall": (exact_spans - trimmed_spans) / checked_spans if checked_spans else None,
        "trim_aware_candidate_recall": exact_spans / checked_spans if checked_spans else None,
        "max_span_tokens": max_span_tokens,
        "rejected_rows_by_reason": {reason: sorted(set(ids)) for reason, ids in sorted(rejected.items())},
        "qualified_hard_negative_spans": hard_negative_spans,
        "token_representable_hard_negative_spans": hard_negative_exact,
        "hard_negative_target_rows": len({example.row_id for example in examples if example.negative_evidence}),
        "hard_negative_coverage_fraction": len({example.row_id for example in examples if example.negative_evidence}) / len(examples) if examples else 0.0,
        "hard_negative_loss_enabled": hard_negative_exact > 0,
        "ranking_calibrated_by_hard_negatives": hard_negative_exact > 0,
        "rejected_hard_negative_rows_by_reason": {
            reason: sorted(set(ids)) for reason, ids in sorted(hard_negative_rejected.items())
        },
        "family_span_reachability": {
            family: {"exact": counts[0], "total": counts[1]} for family, counts in sorted(family_spans.items())
        },
        "tiny_fit_ready": checked_rows == TINY_FIT_SIZE and not rejected,
    }


def select_token_aligned_tiny_fit(
    verified_rows: Sequence[Mapping[str, Any]],
    list_pool_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    list_pool_sha256: str,
    verified_sha256: str,
    seed_tiny_fit_rows: Sequence[Mapping[str, Any]] = (),
    per_family: int = 8,
    max_span_tokens: int = 64,
) -> dict[str, Any]:
    """Deterministically pick train-family list rows using CPU tokenizer contracts."""
    if list_pool_sha256 != PHASE50_LIST_POOL_SHA256 or verified_sha256 != PHASE46_VERIFIED_SHA256:
        raise ValueError("Phase46 input hash differs from frozen expectation")
    if per_family * 4 != TINY_FIT_SIZE:
        raise ValueError("tiny-fit contract is fixed at eight examples per four train families")
    family_to_split = _split_families(
        sorted({str(row.get("source_family")) for row in list_pool_rows})
    )
    train_families = sorted(family for family, split in family_to_split.items() if split == "train")
    if len(train_families) != 4:
        raise ValueError("Phase50 train family assignment changed")
    source_by_id = {row_key(row): row for row in verified_rows}
    candidates = [
        row
        for row in list_pool_rows
        if family_to_split.get(str(row.get("source_family"))) == "train"
        and row.get("field_type") == "list"
        and row.get("status") == "present"
        and int(row.get("value_count", 0)) >= 2
    ]
    candidates.sort(key=lambda row: (hashlib.sha256(f"phase50-tinyfit-token-v2\x1f{row_key(row)}".encode()).hexdigest(), row_key(row)))
    selected: dict[str, list[dict[str, Any]]] = {family: [] for family in train_families}
    rejected: Counter[str] = Counter()
    from clairlet.research.phase50_native_extraction import character_span_to_token_span

    def token_qualified(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
        key = row_key(metadata)
        source = source_by_id.get(key)
        if source is None:
            rejected["source_row_missing"] += 1
            return None
        if metadata.get("rights_status") not in {
            "qualified_with_conditions",
            "qualified_with_attribution",
            "qualified_with_source_conditions",
        }:
            rejected["rights_unresolved"] += 1
            return None
        if not isinstance(metadata.get("license_artifact"), Mapping) and not metadata.get("rights_basis_and_conditions"):
            rejected["rights_basis_missing"] += 1
            return None
        document = str(source.get("document", ""))
        values = source.get("value")
        original_offsets = metadata.get("evidence_offsets", [])
        if not isinstance(values, list) or len(values) != len(original_offsets):
            rejected["value_evidence_count_mismatch"] += 1
            return None
        encoded = tokenizer(document, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
        offsets = tuple((int(a), int(b)) for a, b in encoded["offset_mapping"])
        training_offsets = []
        token_spans = []
        trim_counts = []
        valid = True
        for index, item in enumerate(original_offsets):
            start, end = int(item[0]), int(item[1])
            train_start, train_end = start, end
            try:
                token_span = character_span_to_token_span(train_start, train_end, offsets, document)
            except ValueError:
                try:
                    train_start, train_end = whitespace_only_trim(document, (start, end))
                    token_span = character_span_to_token_span(train_start, train_end, offsets, document)
                except ValueError:
                    valid = False
                    break
            if token_span[1] - token_span[0] > max_span_tokens:
                valid = False
                break
            if not isinstance(values[index], str) or document[train_start:train_end] != values[index]:
                valid = False
                break
            training_offsets.append([train_start, train_end])
            token_spans.append(list(token_span))
            trim_counts.append((train_start - start) + (end - train_end))
        if not valid:
            rejected["not_exact_after_whitespace_trim"] += 1
            return None
        record = dict(metadata)
        record["original_evidence_offsets"] = original_offsets
        record["training_evidence_offsets"] = training_offsets
        record["training_token_spans"] = token_spans
        record["whitespace_trimmed_character_count"] = sum(trim_counts)
        record["tokenizer_model_id"] = "Qwen/Qwen3.5-0.8B-Base"
        record["tokenizer_revision"] = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
        return record

    candidate_by_id = {row_key(row): row for row in candidates}
    selected_ids: set[str] = set()
    seed_kept = 0
    for seed in seed_tiny_fit_rows:
        key = row_key(seed)
        metadata = candidate_by_id.get(key)
        if metadata is None:
            rejected["seed_not_in_train_list_pool"] += 1
            continue
        family = str(metadata["source_family"])
        if len(selected[family]) >= per_family:
            continue
        record = token_qualified(metadata)
        if record is not None:
            selected[family].append(record)
            selected_ids.add(key)
            seed_kept += 1
    for metadata in candidates:
        family = str(metadata["source_family"])
        key = row_key(metadata)
        if len(selected[family]) >= per_family or key in selected_ids:
            continue
        record = token_qualified(metadata)
        if record is not None:
            selected[family].append(record)
            selected_ids.add(key)
    if any(len(selected[family]) != per_family for family in train_families):
        raise ValueError(f"insufficient strictly representable candidates per train family: { {f: len(v) for f,v in selected.items()} }")
    selected_rows = [row for family in train_families for row in selected[family]]
    result = {
        "schema": "clairlet.phase50.tiny-fit-token-aligned.v1",
        "selection_policy": "stable_sha256_by_source_family; 8 rows per Phase50 train family",
        "boundary_policy": "exact token boundaries or leading/trailing whitespace trim only; no nonspace snapping",
        "source_list_pool_sha256": list_pool_sha256,
        "source_verified_sha256": verified_sha256,
        "supersedes_manifest_sha256": PHASE50_TINY_FIT_SHA256,
        "seed_manifest_sha256": PHASE50_TINY_FIT_SHA256 if seed_tiny_fit_rows else None,
        "seed_rows_retained": seed_kept,
        "family_to_split": family_to_split,
        "rows_per_family": per_family,
        "row_count": len(selected_rows),
        "family_counts": {family: len(selected[family]) for family in train_families},
        "candidate_rejections": dict(rejected),
        "rows": selected_rows,
    }
    result["manifest_sha256"] = canonical_sha256(result)
    return result


def native_batch_for_group(
    group: Sequence[NativeTrainingExample],
    tokenizer: Any,
    device: Any,
    *,
    include_gold: bool = True,
    answerability_enabled: bool = False,
    parameters_candidate_domain: bool = False,
) -> tuple[Any, Any]:
    """Tokenize one shared source plus its fields and make strict span targets."""
    import torch

    from clairlet.research.phase50_native_extraction import (
        FieldRequest,
        GoldField,
        NativeBatch,
        character_span_to_token_span,
        parameters_section_identifier_token_spans,
    )

    if not group or len({example.document for example in group}) != 1:
        raise ValueError("group must contain fields from exactly one source document")
    document = group[0].document
    doc_enc = tokenizer(document, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    input_ids = torch.tensor([doc_enc["input_ids"]], dtype=torch.long, device=device)
    attention_mask = torch.tensor([doc_enc.get("attention_mask", [1] * input_ids.shape[1])], dtype=torch.long, device=device)
    offsets = tuple((int(a), int(b)) for a, b in doc_enc["offset_mapping"])
    query_encodings = [tokenizer(example.query, add_special_tokens=True, truncation=False)["input_ids"] for example in group]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer requires a pad or EOS token for batched field queries")
    width = max(map(len, query_encodings))
    query_ids = torch.full((len(group), width), int(pad_id), dtype=torch.long, device=device)
    query_mask = torch.zeros_like(query_ids)
    gold = []
    requests = []
    for index, (example, ids) in enumerate(zip(group, query_encodings)):
        query_ids[index, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        query_mask[index, : len(ids)] = 1
        candidate_spans = (
            parameters_section_identifier_token_spans(document, offsets)
            if parameters_candidate_domain else None
        )
        requests.append(
            FieldRequest(
                example.row_id, example.query, example.value_type, example.is_list, candidate_spans
            )
        )
        if include_gold:
            token_spans = tuple(
                character_span_to_token_span(start, end, offsets, document) for start, end in example.evidence
            )
            negative_token_spans = tuple(
                character_span_to_token_span(start, end, offsets, document)
                for start, end in example.negative_evidence
            )
            gold.append(
                GoldField(
                    field_id=example.row_id,
                    spans=token_spans,
                    cardinality=(len(token_spans) if example.is_list else (1 if token_spans else 0)),
                    answerable=(example.status == "present") if answerability_enabled else None,
                    negative_spans=negative_token_spans,
                    negative_provenance=example.negative_provenance,
                )
            )
    batch = NativeBatch(tuple(requests), query_ids, query_mask, tuple(gold))
    return (input_ids, attention_mask, document, offsets), batch


def run_native_train_steps(
    model: Any,
    grouped_examples: Sequence[Sequence[NativeTrainingExample]],
    tokenizer: Any,
    optimizer: Any,
    *,
    steps: int,
    device: Any,
    start_step: int = 0,
    checkpoint_callback: Any | None = None,
    parameters_candidate_domain: bool = False,
) -> dict[str, Any]:
    """Execute a fixed exposure schedule when explicitly invoked by an authorized caller.

    This function is not called by the CLI. It records nonzero finite gradients
    to both native heads and LoRA parameters at every update.
    """
    import time

    import torch

    if steps < 1 or not grouped_examples:
        raise ValueError("training requires positive steps and nonempty grouped examples")
    model.train()
    start = time.perf_counter()
    history = []
    for step in range(steps):
        counters_before = vars(model.counters).copy()
        group = grouped_examples[(start_step + step) % len(grouped_examples)]
        (input_ids, attention_mask, document, offsets), batch = native_batch_for_group(
            group,
            tokenizer,
            device,
            answerability_enabled=bool(getattr(model.head, "answerability_enabled", False)),
            parameters_candidate_domain=parameters_candidate_domain,
        )
        optimizer.zero_grad(set_to_none=True)
        encoded = model.encode_document(
            input_ids,
            attention_mask,
            source_text=document,
            offset_mapping=offsets,
        )
        losses = model.compute_loss(encoded, batch)
        if not torch.isfinite(losses.total):
            raise FloatingPointError(f"nonfinite Phase50 objective at step {step + 1}")
        losses.total.backward()
        head_grads = [p.grad for name, p in model.named_parameters() if name.startswith("head.") and p.grad is not None]
        adapter_grads = [p.grad for name, p in model.named_parameters() if "lora_" in name and p.grad is not None]
        for name, grads in (("head", head_grads), ("adapter", adapter_grads)):
            if not grads or any(not torch.isfinite(grad).all() for grad in grads) or not any(torch.count_nonzero(grad) for grad in grads):
                raise RuntimeError(f"Phase50 step {step + 1} lacks finite nonzero {name} gradients")
        optimizer.step()
        history.append({
            "step": step + 1,
            "loss_total": float(losses.total.detach().cpu()),
            "loss_span_set": float(losses.span_set.detach().cpu()),
            "loss_span_positive": float(losses.span_positive.detach().cpu()),
            "loss_span_negative": float(losses.span_negative.detach().cpu()),
            "loss_span_relative": float(losses.span_relative.detach().cpu()),
            "loss_cardinality": float(losses.cardinality.detach().cpu()),
            "loss_answerability": None if losses.answerability is None else float(losses.answerability.detach().cpu()),
            "document_encoding_calls": model.counters.document_encoding_calls - counters_before["document_encoding_calls"],
            "document_tokens": model.counters.document_tokens - counters_before["document_tokens"],
            "query_encoding_calls": model.counters.query_encoding_calls - counters_before["query_encoding_calls"],
            "query_sequences": model.counters.query_sequences - counters_before["query_sequences"],
            "query_tokens": model.counters.query_tokens - counters_before["query_tokens"],
            "head_gradients_finite_nonzero": True,
            "lora_gradients_finite_nonzero": True,
            "rows_seen": len(group),
        })
        if checkpoint_callback is not None:
            checkpoint_callback(step + 1, model, optimizer, history[-1])
    return {
        "optimizer_steps": steps,
        "rows_seen": sum(item["rows_seen"] for item in history),
        "wall_seconds": time.perf_counter() - start,
        "trainable_parameters": model.trainable_parameter_count(),
        "forward_counters": vars(model.counters).copy(),
        "steps": history,
    }


def run_native_tiny_fit_gate(
    model: Any,
    examples: Sequence[NativeTrainingExample],
    tokenizer: Any,
    optimizer: Any,
    *,
    max_updates: int,
    device: Any,
    evaluation_interval: int = 1,
    stop_at_monotonic: float | None = None,
    checkpoint_callback: Any | None = None,
    parameters_candidate_domain: bool = False,
) -> dict[str, Any]:
    """Run the predeclared 32-list memorization gate when explicitly authorized."""
    if len(examples) != TINY_FIT_SIZE or any(not item.is_list for item in examples):
        raise ValueError("tiny-fit gate requires exactly 32 qualified list examples")
    if max_updates < 1 or evaluation_interval < 1:
        raise ValueError("max_updates and evaluation_interval must be positive")
    import time

    groups = group_native_examples(examples)
    normalized_rows = [
        {
            "stable_id": item.row_id,
            "source_family": item.family,
            "document": item.document,
            "field_type": "list",
            "status": item.status,
            "value": list(item.values),
            "evidence": [list(span) for span in item.evidence],
        }
        for item in examples
    ]
    history = []
    training_steps = []
    best: dict[str, Any] | None = None
    for update in range(max_updates):
        if stop_at_monotonic is not None and time.monotonic() >= stop_at_monotonic:
            break
        step_result = run_native_train_steps(
            model, groups, tokenizer, optimizer, steps=1, device=device, start_step=update,
            parameters_candidate_domain=parameters_candidate_domain,
        )
        step_loss = step_result["steps"][0]
        step_loss["step"] = update + 1
        training_steps.append(step_loss)
        is_eval_step = (update + 1) % evaluation_interval == 0 or update + 1 == max_updates
        if not is_eval_step:
            continue
        if stop_at_monotonic is not None and time.monotonic() >= stop_at_monotonic:
            break
        predictions, inference = run_native_inference(
            model, examples, tokenizer, device=device,
            parameters_candidate_domain=parameters_candidate_domain,
        )
        adapted = native_predictions(examples, predictions)
        scores = score_predictions(normalized_rows, adapted)
        exact_span_rows = 0
        exact_cardinality_rows = 0
        valid_rows = 0
        for row, example in zip(normalized_rows, examples):
            pred = adapted.get(example.row_id)
            if pred is None:
                continue
            exact_span_rows += int(pred.spans == example.evidence)
            exact_cardinality_rows += int(len(pred.values) == len(example.values) == len(pred.spans))
            valid_rows += int(pred.complete and pred.status in {"present", "missing"})
        check = tiny_fit_gate(
            exact_ordered_lists=scores["list_exact_count"],
            examples=len(examples),
            all_member_spans_exact=exact_span_rows == len(examples),
            all_cardinalities_exact=exact_cardinality_rows == len(examples),
            all_assemblies_valid=valid_rows == len(examples),
            finite_head_gradients=True,
            nonzero_head_gradients=True,
            finite_adapter_gradients=True,
            nonzero_adapter_gradients=True,
        )
        snapshot = {
            "update": update + 1,
            "all_pass": check["all_pass"],
            "exact_ordered_lists": scores["list_exact_count"],
            "exact_list_rate": scores["list_exact_rate"],
            "exact_span_rows": exact_span_rows,
            "exact_cardinality_rows": exact_cardinality_rows,
            "valid_assembly_rows": valid_rows,
            "step": step_result,
            "inference": inference,
        }
        history.append(snapshot)
        best = snapshot
        if checkpoint_callback is not None:
            checkpoint_callback(update + 1, model, snapshot)
        if check["all_pass"]:
            break
    return {
        "gate": "tiny_fit_32_list",
        "examples": len(examples),
        "updates": len(training_steps),
        "evaluation_interval": evaluation_interval,
        "passed": bool(best and best["all_pass"]),
        "best_snapshot": best,
        "history": history,
        "training_steps": training_steps,
        "interpretation": "learnability only; no generalization claim",
    }


def load_qwen35_native(
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B-Base",
    revision: str = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    device: Any = "cpu",
    dtype: Any | None = None,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    answerability_enabled: bool = False,
) -> tuple[Any, Any]:
    """Load the pinned parent from local cache and construct the joint native model.

    `local_files_only=True` is fixed. The function never downloads weights.
    Calling it may allocate CPU/GPU memory; it is intentionally absent from CLI.
    """
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from clairlet.research.phase50_native_extraction import JointNativeExtractor, install_lora

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("pinned tokenizer has neither pad nor EOS token")
        tokenizer.pad_token_id = tokenizer.eos_token_id
    selected_dtype = dtype or (torch.bfloat16 if str(device).startswith("cuda") else torch.float32)
    full_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=selected_dtype,
        local_files_only=True,
    ).to(device)
    backbone = full_model.model.language_model
    hidden_size = getattr(full_model.config.text_config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(backbone.config, "hidden_size")
    lora_modules = install_lora(backbone, rank=lora_rank, alpha=lora_alpha)
    native = JointNativeExtractor(
        backbone,
        hidden_size=hidden_size,
        answerability_enabled=answerability_enabled,
    ).to(device)
    native._phase50_parent_model_id = model_id
    native._phase50_parent_revision = revision
    native._phase50_lora_modules = lora_modules
    return native, tokenizer


def load_qwen35_tokenizer(
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B-Base",
    revision: str = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
) -> Any:
    """Load only the pinned fast tokenizer from local cache; never fetch weights."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("Phase50 exact evidence preflight requires a fast offset tokenizer")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_qwen35_generator(
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B-Base",
    revision: str = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    device: Any = "cpu",
    dtype: Any | None = None,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
) -> tuple[Any, Any]:
    """Load the same pinned parent for the matched constrained-SFT control."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("pinned tokenizer has neither pad nor EOS token")
        tokenizer.pad_token_id = tokenizer.eos_token_id
    selected_dtype = dtype or (torch.bfloat16 if str(device).startswith("cuda") else torch.float32)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=selected_dtype, local_files_only=True
    ).to(device)
    model = get_peft_model(
        base,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    model._phase50_parent_model_id = model_id
    model._phase50_parent_revision = revision
    return model, tokenizer


def run_constrained_sft_steps(
    model: Any,
    rows_by_group: Sequence[Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    optimizer: Any,
    *,
    steps: int,
    device: Any,
    start_step: int = 0,
    checkpoint_callback: Any | None = None,
) -> dict[str, Any]:
    """Train the existing prompt/completion objective on the same doc groups.

    Generation-time grammar constraints remain an inference adapter and must be
    held identical across checkpoints. This function trains only source-owned
    prompt/completion labels; no gold list lengths are introduced.
    """
    import time

    import torch

    if steps < 1 or not rows_by_group:
        raise ValueError("training requires positive steps and nonempty grouped rows")
    if any(not row.get("prompt") or not row.get("completion") for group in rows_by_group for row in group):
        raise ValueError("constrained SFT control requires frozen prompt/completion targets")
    model.train()
    start = time.perf_counter()
    objective_tokens = input_tokens = rows_seen = 0
    losses_history = []
    for step in range(steps):
        group = rows_by_group[(start_step + step) % len(rows_by_group)]
        sequences: list[list[int]] = []
        prefix_lengths: list[int] = []
        for row in group:
            prefix = tokenizer(str(row["prompt"]), add_special_tokens=False)["input_ids"]
            completion = tokenizer(str(row["completion"]), add_special_tokens=False)["input_ids"]
            if not completion:
                raise ValueError(f"empty supervised completion for {row_key(row)}")
            sequences.append(list(prefix) + list(completion))
            prefix_lengths.append(len(prefix))
        width = max(map(len, sequences))
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("tokenizer requires a pad token")
        input_ids = torch.full((len(group), width), int(pad_id), dtype=torch.long, device=device)
        attention = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        for index, (sequence, prefix_len) in enumerate(zip(sequences, prefix_lengths)):
            ids = torch.tensor(sequence, dtype=torch.long, device=device)
            input_ids[index, : len(sequence)] = ids
            attention[index, : len(sequence)] = 1
            labels[index, prefix_len : len(sequence)] = ids[prefix_len:]
        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, attention_mask=attention, labels=labels, use_cache=False)
        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite Phase50 generative loss at step {step + 1}")
        loss.backward()
        grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None]
        if not grads or any(not torch.isfinite(grad).all() for grad in grads) or not any(torch.count_nonzero(grad) for grad in grads):
            raise RuntimeError(f"Phase50 generative arm lacks finite nonzero LoRA gradients at step {step + 1}")
        optimizer.step()
        step_tokens = int(attention.sum().item())
        target_tokens = int((labels != -100).sum().item())
        input_tokens += step_tokens
        objective_tokens += target_tokens
        rows_seen += len(group)
        losses_history.append({"step": step + 1, "loss": float(loss.detach().cpu()), "rows": len(group), "input_tokens": step_tokens, "objective_tokens": target_tokens, "forward_calls": 1})
        if checkpoint_callback is not None:
            checkpoint_callback(step + 1, model, optimizer, losses_history[-1])
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return {
        "optimizer_steps": steps,
        "rows_seen": rows_seen,
        "document_presentations": rows_seen,
        "input_tokens": input_tokens,
        "objective_tokens": objective_tokens,
        "document_encoding_calls": 0,
        "forward_calls": steps,
        "estimated_training_flops_dense_6n": 6 * parameters * input_tokens,
        "estimated_training_flops_note": "dense 6*N*token proxy; actual architecture FLOPs not profiled",
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "total_parameters": parameters,
        "wall_seconds": time.perf_counter() - start,
        "steps": losses_history,
    }


def save_trainable_checkpoint(
    model: Any,
    output_dir: Path,
    *,
    parent_model_id: str,
    parent_revision: str,
    step: int,
    resource_ledger: Mapping[str, Any],
) -> dict[str, Any]:
    """Save only LoRA/head tensors and immutable parent provenance."""
    from safetensors.torch import save_file

    if step < 0:
        raise ValueError("checkpoint step must be non-negative")
    output_dir.mkdir(parents=True, exist_ok=True)
    trainable = {
        name: parameter.detach().to(device="cpu", dtype=parameter.dtype).contiguous()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not trainable:
        raise ValueError("refusing to save checkpoint without trainable tensors")
    tensor_path = output_dir / "native_adapter.safetensors"
    save_file(trainable, str(tensor_path))
    metadata = {
        "schema": "clairlet.phase50.native-checkpoint.v1",
        "parent_model_id": parent_model_id,
        "parent_revision": parent_revision,
        "step": step,
        "trainable_parameter_count": sum(value.numel() for value in trainable.values()),
        "adapter_sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
        "resource_ledger": dict(resource_ledger),
    }
    write_json(output_dir / "checkpoint.json", metadata)
    return metadata


def run_native_inference(
    model: Any,
    examples: Sequence[NativeTrainingExample],
    tokenizer: Any,
    *,
    device: Any,
    parameters_candidate_domain: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run native inference with one document encoding per exact document group."""
    import statistics
    import time

    import torch

    from clairlet.research.phase50_native_extraction import (
        assemble_typed_value,
        select_non_overlapping_spans,
        strict_character_spans,
    )

    model.eval()
    model.reset_counters()
    predictions: dict[str, Any] = {}
    trace: dict[str, Any] = {}
    elapsed: list[float] = []
    with torch.inference_mode():
        for group in group_native_examples(examples):
            (input_ids, attention_mask, document, offsets), batch = native_batch_for_group(
                group,
                tokenizer,
                device,
                include_gold=False,
                parameters_candidate_domain=parameters_candidate_domain,
            )
            start_time = time.perf_counter()
            encoded = model.encode_document(
                input_ids, attention_mask, source_text=document, offset_mapping=offsets
            )
            logits_by_field = model.predict_fields(encoded, batch)
            elapsed.append(time.perf_counter() - start_time)
            for example, logits in zip(group, logits_by_field):
                request = batch.requests[[item.field_id for item in batch.requests].index(example.row_id)]
                is_answerable = (
                    logits.answerability_logits is None
                    or int(logits.answerability_logits.argmax(dim=-1).item()) == 1
                )
                spans = (
                    select_non_overlapping_spans(
                        logits.span_scores,
                        logits.cardinality_logits,
                        max_span_tokens=model.max_span_tokens,
                        allowed_spans=request.candidate_spans,
                    )
                    if is_answerable
                    else ()
                )
                char_spans = strict_character_spans(document, spans, offsets)
                prediction = assemble_typed_value(request, char_spans)
                predictions[example.row_id] = prediction
                trace[example.row_id] = {
                    "field_id": example.row_id,
                    "status": prediction.status,
                    "spans": [{"start": span.start, "end": span.end, "text": span.text} for span in prediction.spans],
                    "value": prediction.value,
                    "cardinality": prediction.cardinality,
                    "complete": prediction.complete,
                    "reason": prediction.reason,
                }
    counters = vars(model.counters).copy()
    if str(device).startswith("cuda"):
        counters["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    counters.update(
        {
            "inference_wall_seconds": sum(elapsed),
            "field_latency_p50_ms": statistics.median(elapsed) * 1000 if elapsed else None,
            "field_latency_p95_ms": sorted(elapsed)[min(len(elapsed) - 1, math.ceil(len(elapsed) * 0.95) - 1)] * 1000 if elapsed else None,
            "generated_tokens": 0,
            "generation_forward_calls": 0,
        }
    )
    return predictions, {"counters": counters, "raw_predictions": trace}


def clustered_paired_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, FieldPrediction],
    intervention: Mapping[str, FieldPrediction],
    *,
    metric: str = "list_exact",
    replicates: int = 10_000,
    seed: int = 501,
) -> dict[str, Any]:
    """Percentile paired bootstrap over source-family clusters."""
    import random

    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    scored_a = score_predictions(rows, baseline)["per_row"]
    scored_b = score_predictions(rows, intervention)["per_row"]
    families: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        key = row_key(row)
        a = scored_a[key]
        b = scored_b[key]
        if metric == "list_exact" and a["is_list"]:
            families[_family(row)].append(float(bool(b["list_exact"]) - bool(a["list_exact"])))
        elif metric == "single_exact" and not a["is_list"]:
            families[_family(row)].append(float(bool(b["single_exact"]) - bool(a["single_exact"])))
    clusters = [values for values in families.values() if values]
    if not clusters:
        raise ValueError(f"no rows for paired metric {metric}")
    observed = sum(sum(x) for x in clusters) / sum(map(len, clusters))
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(replicates):
        selected = [rng.choice(clusters) for _ in clusters]
        denom = sum(map(len, selected))
        samples.append(sum(sum(x) for x in selected) / denom)
    samples.sort()
    lo = samples[math.floor(0.025 * (replicates - 1))]
    hi = samples[math.floor(0.975 * (replicates - 1))]
    return {
        "metric": metric,
        "family_clusters": len(clusters),
        "paired_delta": observed,
        "ci95_percentile": [lo, hi],
        "positive_lower_bound": lo > 0,
        "minimum_families_gate": len(clusters) >= MIN_EVAL_FAMILIES,
        "replicates": replicates,
        "seed": seed,
    }


def evaluate_gates(
    metrics: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    *,
    candidate_recall_min: float = 0.95,
    exact_list_gain_min: float = 0.05,
    single_span_drop_max: float = 0.02,
    member_recall_drop_max: float = 0.0,
) -> dict[str, Any]:
    gates = {
        "candidate_recall": metrics.get("candidate_recall") is not None
        and metrics["candidate_recall"] >= candidate_recall_min,
        "exact_list_gain": bootstrap.get("paired_delta", -1.0) >= exact_list_gain_min,
        "positive_family_ci_lower_bound": bootstrap.get("ci95_percentile", [0])[0] > 0,
        "single_span_regression": metrics.get("single_span_delta") is not None
        and metrics["single_span_delta"] >= -single_span_drop_max,
        "member_recall_non_degradation": metrics.get("member_recall_delta") is not None
        and metrics["member_recall_delta"] >= -member_recall_drop_max,
        "enough_eval_families": bootstrap.get("family_clusters", 0) >= MIN_EVAL_FAMILIES,
    }
    return {"gates": gates, "all_pass": all(gates.values())}


class ExperimentArm(Protocol):
    """Minimum model adapter API used by a future authorized runner."""

    counters: Any

    def reset_counters(self) -> None: ...

    def encode_document(self, document: str) -> Any: ...

    def compute_loss(self, encoded: Any, batch: Any) -> Mapping[str, Any]: ...

    def predict_fields(self, encoded: Any, batch: Any) -> Any: ...


@dataclass
class ArmLedger:
    arm: str
    checkpoint_sha256: str
    trainable_parameters: int
    document_presentations: int = 0
    query_presentations: int = 0
    optimizer_steps: int = 0
    objective_tokens: int = 0
    wall_seconds: float = 0.0
    estimated_training_flops: int | None = None
    peak_gpu_memory_bytes: int | None = None
    document_encoding_calls: int = 0
    query_encoding_calls: int = 0
    generation_forward_calls: int = 0
    inference_seconds: list[float] | None = None
    generated_tokens: int = 0


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _read_json_or_jsonl(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="freeze approved row identities and source-family splits")
    freeze.add_argument("--rows", type=Path, required=True, help="JSONL rows under rights review")
    freeze.add_argument("--rights", type=Path, required=True, help="row-level rights decision JSON")
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument(
        "--prior-exposed-training-only",
        action="store_true",
        help="lock every qualified source family to train; never treat prior exposure as heldout",
    )
    validate = commands.add_parser("validate", help="verify row hashes against a frozen manifest")
    validate.add_argument("--rows", type=Path, required=True)
    validate.add_argument("--manifest", type=Path, required=True)
    phase50 = commands.add_parser("freeze-phase50", help="verify and freeze all Phase50 input hashes/splits")
    phase50.add_argument("--verified", type=Path, required=True)
    phase50.add_argument("--list-pool", type=Path, required=True)
    phase50.add_argument(
        "--tiny-fit",
        type=Path,
        required=True,
        help="canonical: artifacts/phase50_tiny_fit_32_token_aligned_with_negatives.json (SHA-256 7fc4e602…)",
    )
    phase50.add_argument("--rights-review", type=Path, required=True)
    phase50.add_argument("--hard-negatives", type=Path, required=True)
    phase50.add_argument("--phase27-train-only", type=Path, required=True)
    phase50.add_argument("--phase27-scalar-train-only", type=Path, required=True)
    phase50.add_argument("--phase27-source-rows", type=Path, required=True)
    phase50.add_argument("--output", type=Path, required=True)
    tok_audit = commands.add_parser("tokenizer-preflight", help="CPU-only strict offset audit of the frozen tiny-fit set")
    tok_audit.add_argument("--verified", type=Path, required=True)
    tok_audit.add_argument("--tiny-fit", type=Path, required=True)
    tok_audit.add_argument("--hard-negatives", type=Path, required=True)
    tok_audit.add_argument("--split-manifest", type=Path, required=True)
    tok_audit.add_argument("--output", type=Path)
    tok_audit.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B-Base")
    tok_audit.add_argument("--revision", default="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68")
    prepare50 = commands.add_parser("prepare-phase50", help="materialize frozen matched train rows without loading models")
    prepare50.add_argument("--verified", type=Path, required=True)
    prepare50.add_argument("--list-pool", type=Path, required=True)
    prepare50.add_argument("--rights-review", type=Path, required=True)
    prepare50.add_argument(
        "--tiny-fit",
        type=Path,
        required=True,
        help="must match the frozen with-negatives tiny-fit manifest (SHA-256 7fc4e602…)",
    )
    prepare50.add_argument("--hard-negatives", type=Path, required=True)
    prepare50.add_argument("--phase27-train-only", type=Path, required=True)
    prepare50.add_argument("--phase27-scalar-train-only", type=Path, required=True)
    prepare50.add_argument("--phase27-source-rows", type=Path, required=True)
    prepare50.add_argument("--split-manifest", type=Path, required=True)
    prepare50.add_argument("--output", type=Path, required=True)
    select_fit = commands.add_parser("select-token-aligned-tiny-fit", help="select a deterministic tokenizer-representable 32-row fit set")
    select_fit.add_argument("--verified", type=Path, required=True)
    select_fit.add_argument("--list-pool", type=Path, required=True)
    select_fit.add_argument("--seed-tiny-fit", type=Path, required=True)
    select_fit.add_argument("--hard-negatives", type=Path, required=True)
    select_fit.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare-native", help="audit explicit rights-approved native supervision")
    prepare.add_argument("--rows", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--rights", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = _read_jsonl(args.rows) if hasattr(args, "rows") else []
    if args.command == "freeze":
        rights_bytes = args.rights.read_bytes()
        rights = _read_json_or_jsonl(args.rights)
        if isinstance(rights, list):
            rights = {"rows": rights}
        manifest = freeze_split(
            rows,
            rights,
            rights_manifest_sha256=hashlib.sha256(rights_bytes).hexdigest(),
            prior_exposed_training_only=args.prior_exposed_training_only,
        )
        write_json(args.output, manifest)
        print(json.dumps({"manifest_sha256": manifest["manifest_sha256"], "families": manifest["family_to_split"], "split_row_counts": manifest["split_row_counts"], "tiny_fit_ready": manifest["tiny_fit_ready"], "family_ci_gate_feasible": manifest["family_ci_gate_feasible"]}, indent=2, sort_keys=True))
        return
    if args.command == "freeze-phase50":
        verified_rows = _read_jsonl(args.verified)
        list_pool = _read_jsonl(args.list_pool)
        tiny_payload = _read_json_or_jsonl(args.tiny_fit)
        tiny_fit = tiny_payload.get("rows", []) if isinstance(tiny_payload, Mapping) else tiny_payload
        if not isinstance(tiny_fit, list):
            raise SystemExit("tiny-fit manifest must contain a rows array")
        phase27_rows = _read_jsonl(args.phase27_train_only)
        phase27_scalar_rows = _read_jsonl(args.phase27_scalar_train_only)
        phase27_source_rows = _read_jsonl(args.phase27_source_rows)
        hard_negative_rows = _read_jsonl(args.hard_negatives)
        manifest = build_frozen_phase50_manifest(
            verified_rows,
            list_pool,
            tiny_fit,
            list_pool_sha256=hashlib.sha256(args.list_pool.read_bytes()).hexdigest(),
            tiny_fit_sha256=hashlib.sha256(args.tiny_fit.read_bytes()).hexdigest(),
            rights_review_sha256=hashlib.sha256(args.rights_review.read_bytes()).hexdigest(),
            phase27_train_only_sha256=hashlib.sha256(args.phase27_train_only.read_bytes()).hexdigest(),
            phase27_scalar_train_only_sha256=hashlib.sha256(args.phase27_scalar_train_only.read_bytes()).hexdigest(),
            hard_negative_sha256=hashlib.sha256(args.hard_negatives.read_bytes()).hexdigest(),
            verified_sha256=hashlib.sha256(args.verified.read_bytes()).hexdigest(),
            phase27_train_only_rows=phase27_rows,
            phase27_scalar_train_only_rows=phase27_scalar_rows,
            phase27_source_rows=phase27_source_rows,
            hard_negative_rows=hard_negative_rows,
        )
        write_json(args.output, manifest)
        print(json.dumps({
            "manifest_sha256": manifest["manifest_sha256"],
            "family_to_split": manifest["family_to_split"],
            "split_row_counts": manifest["split_row_counts"],
            "tiny_fit_rows": len(manifest["tiny_fit_list_row_ids"]),
            "phase27_train_only_rows": len(manifest["phase27_train_only_row_ids"]),
            "phase27_manifest_rows": manifest["phase27_manifest_row_count"],
            "qualified_hard_negative_spans": manifest["qualified_hard_negative_count"],
            "hard_negative_target_rows": manifest["hard_negative_target_row_count"],
            "family_ci_gate_feasible": manifest["family_ci_gate_feasible"],
            "ready_to_train": manifest["ready_to_train"],
        }, indent=2, sort_keys=True))
        return
    if args.command == "select-token-aligned-tiny-fit":
        verified_rows = _read_jsonl(args.verified)
        list_pool = _read_jsonl(args.list_pool)
        verified_sha = hashlib.sha256(args.verified.read_bytes()).hexdigest()
        list_pool_sha = hashlib.sha256(args.list_pool.read_bytes()).hexdigest()
        if verified_sha != PHASE46_VERIFIED_SHA256 or list_pool_sha != PHASE50_LIST_POOL_SHA256:
            raise SystemExit("Phase50 input hashes differ from frozen expectation")
        family_to_split = _split_families(
            sorted({str(row.get("source_family")) for row in list_pool})
        )
        seed_rows = _read_jsonl(args.seed_tiny_fit)
        hard_negative_rows = _read_jsonl(args.hard_negatives)
        hard_negative_map = qualify_explicit_hard_negatives(
            verified_rows,
            seed_rows,
            hard_negative_rows,
            actual_manifest_sha256=hashlib.sha256(args.hard_negatives.read_bytes()).hexdigest(),
        )
        join_phase46_rights_rows(
            verified_rows,
            list_pool,
            expected_manifest_sha256=PHASE50_LIST_POOL_SHA256,
            actual_manifest_sha256=list_pool_sha,
            expected_phase46_source_sha256=PHASE46_VERIFIED_SHA256,
            family_to_split=family_to_split,
        )
        tokenizer = load_qwen35_tokenizer()
        result = select_token_aligned_tiny_fit(
            verified_rows,
            list_pool,
            tokenizer,
            list_pool_sha256=list_pool_sha,
            verified_sha256=verified_sha,
            seed_tiny_fit_rows=seed_rows,
        )
        selected_ids = {row_key(row) for row in result["rows"]}
        if not set(hard_negative_map).issubset(selected_ids):
            raise SystemExit("token-aligned replacement excludes provenance-backed hard-negative targets")
        result["hard_negative_manifest_sha256"] = hashlib.sha256(args.hard_negatives.read_bytes()).hexdigest()
        result["hard_negative_candidate_span_count"] = sum(len(items) for items in hard_negative_map.values())
        result["hard_negative_target_row_count"] = len(hard_negative_map)
        for row in result["rows"]:
            entries = hard_negative_map.get(row_key(row), ())
            row["hard_negative_evidence"] = [item["span"] for item in entries]
            if entries:
                row["hard_negative_provenance"] = "phase50 sibling-role manifest sha256; " + "; ".join(
                    str(item["provenance"]) for item in entries
                )
        result.pop("manifest_sha256", None)
        result["manifest_sha256"] = canonical_sha256(result)
        write_json(args.output, result)
        print(json.dumps({
            "output": str(args.output),
            "row_count": result["row_count"],
            "family_counts": result["family_counts"],
            "candidate_rejections": result["candidate_rejections"],
            "manifest_sha256": result["manifest_sha256"],
        }, indent=2, sort_keys=True))
        return
    if args.command == "tokenizer-preflight":
        split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        verified_rows = _read_jsonl(args.verified)
        tiny_payload = _read_json_or_jsonl(args.tiny_fit)
        tiny_meta = tiny_payload.get("rows", []) if isinstance(tiny_payload, Mapping) else tiny_payload
        verified_sha = hashlib.sha256(args.verified.read_bytes()).hexdigest()
        tiny_sha = hashlib.sha256(args.tiny_fit.read_bytes()).hexdigest()
        if verified_sha != PHASE46_VERIFIED_SHA256:
            raise SystemExit("Phase46 verified source hash differs from frozen expectation")
        if split_manifest.get("tiny_fit_manifest_sha256") != tiny_sha:
            raise SystemExit("tiny-fit manifest hash differs from frozen split")
        tiny_ids = [row_key(row) for row in tiny_meta]
        if split_manifest.get("tiny_fit_list_row_ids") != tiny_ids:
            raise SystemExit("tiny-fit IDs differ from frozen split")
        family_to_split = split_manifest.get("family_to_split", {})
        joined = join_phase46_rights_rows(
            verified_rows,
            tiny_meta,
            expected_manifest_sha256=tiny_sha,
            actual_manifest_sha256=tiny_sha,
            expected_phase46_source_sha256=PHASE46_VERIFIED_SHA256,
            require_tiny_fit_rows=True,
            family_to_split=family_to_split,
        )
        hard_negative_rows = _read_jsonl(args.hard_negatives)
        hard_negative_sha = hashlib.sha256(args.hard_negatives.read_bytes()).hexdigest()
        if hard_negative_sha != split_manifest.get("hard_negative_manifest_sha256"):
            raise SystemExit("hard-negative manifest hash differs from frozen split")
        hard_negative_map = qualify_explicit_hard_negatives(
            verified_rows,
            tiny_meta,
            hard_negative_rows,
            actual_manifest_sha256=hard_negative_sha,
        )
        training_rows = apply_tiny_fit_training_offsets(joined, tiny_meta, hard_negative_map)
        examples = [
            native_training_example(
                row,
                approved_row_ids=set(tiny_ids),
                allowed_families={family for family, split in family_to_split.items() if split == "train"},
            )
            for row in training_rows
        ]
        tokenizer = load_qwen35_tokenizer(model_id=args.model_id, revision=args.revision)
        audit = audit_native_tokenizer(examples, tokenizer)
        if args.output:
            write_json(args.output, audit)
        print(json.dumps(audit, indent=2, sort_keys=True))
        if not audit["tiny_fit_ready"]:
            raise SystemExit("tiny-fit token contract failed; no boundaries were repaired")
        return
    if args.command == "prepare-phase50":
        split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        tiny_fit_sha256 = hashlib.sha256(args.tiny_fit.read_bytes()).hexdigest()
        if split_manifest.get("tiny_fit_manifest_sha256") != PHASE50_TINY_FIT_TOKEN_ALIGNED_WITH_NEGATIVES_SHA256:
            raise SystemExit("frozen split does not pin the canonical with-negatives tiny-fit manifest")
        if tiny_fit_sha256 != PHASE50_TINY_FIT_TOKEN_ALIGNED_WITH_NEGATIVES_SHA256:
            raise SystemExit("tiny-fit file differs from canonical with-negatives manifest")
        verified_rows = _read_jsonl(args.verified)
        list_pool = _read_jsonl(args.list_pool)
        tiny_payload = _read_json_or_jsonl(args.tiny_fit)
        tiny_meta = tiny_payload.get("rows", []) if isinstance(tiny_payload, Mapping) else tiny_payload
        phase27_meta = _read_jsonl(args.phase27_train_only)
        phase27_sources = _read_jsonl(args.phase27_source_rows)
        hard_negatives = _read_jsonl(args.hard_negatives)
        for key, path in (
            ("phase46_verified_sha256", args.verified),
            ("phase46_list_pool_sha256", args.list_pool),
            ("phase46_rights_review_sha256", args.rights_review),
            ("phase27_train_only_manifest_sha256", args.phase27_train_only),
            ("hard_negative_manifest_sha256", args.hard_negatives),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != split_manifest.get(key):
                raise SystemExit(f"{key} differs from frozen split manifest")
        validate_frozen_split(split_manifest, verified_rows)
        phase46_approved_ids = {row_key(row) for row in list_pool}
        phase27_approved_ids = {str(row.get("record_id")) for row in phase27_meta}
        phase27_joined = join_phase27_prior_rows(
            phase27_sources,
            phase27_meta,
            manifest_sha256=hashlib.sha256(args.phase27_train_only.read_bytes()).hexdigest(),
        )
        phase27_scalar_meta = _read_jsonl(args.phase27_scalar_train_only)
        if hashlib.sha256(args.phase27_scalar_train_only.read_bytes()).hexdigest() != split_manifest.get("phase27_scalar_shared_manifest_sha256"):
            raise SystemExit("Phase27 scalar manifest hash differs from frozen split")
        if {str(row.get("record_id", row_key(row))) for row in phase27_scalar_meta} != {
            str(row.get("record_id")) for row in phase27_joined
        }:
            raise SystemExit("Phase27 scalar train rows differ from independently frozen crosswalk")
        tiny_joined = join_phase46_rights_rows(
            verified_rows,
            tiny_meta,
            expected_manifest_sha256=split_manifest["tiny_fit_manifest_sha256"],
            actual_manifest_sha256=hashlib.sha256(args.tiny_fit.read_bytes()).hexdigest(),
            expected_phase46_source_sha256=PHASE46_VERIFIED_SHA256,
            require_tiny_fit_rows=True,
            family_to_split=split_manifest["family_to_split"],
        )
        hard_negative_map = qualify_explicit_hard_negatives(
            verified_rows,
            tiny_meta,
            hard_negatives,
            actual_manifest_sha256=hashlib.sha256(args.hard_negatives.read_bytes()).hexdigest(),
        )
        tiny_training_rows = apply_tiny_fit_training_offsets(tiny_joined, tiny_meta)
        tiny_by_id = {row_key(row): row for row in tiny_training_rows}
        family_allowlist = {family for family, split in split_manifest["family_to_split"].items() if split == "train"}
        family_allowlist.update(str(row.get("source_family")) for row in phase27_joined)
        approved = phase46_approved_ids | phase27_approved_ids
        source_by_id = {row_key(row): row for row in verified_rows}
        examples = []
        for key in split_manifest["split_row_ids"]["train"]:
            source = tiny_by_id.get(key, source_by_id[key])
            examples.append(native_training_example(source, approved_row_ids=approved, allowed_families=family_allowlist))
        examples.extend(
            native_training_example(row, approved_row_ids=approved, allowed_families=family_allowlist)
            for row in phase27_joined
        )
        if len(examples) != split_manifest["combined_train_only_row_count"]:
            raise SystemExit("prepared matched training row count differs from frozen manifest")
        payload = {
            "schema": "clairlet.phase50.prepared-training.v1",
            "split_manifest_sha256": split_manifest["manifest_sha256"],
            "same_train_rows_for_arms": True,
            "train_row_count": len(examples),
            "phase46_train_rows": len(split_manifest["split_row_ids"]["train"]),
            "phase27_prior_train_rows": len(phase27_joined),
            "phase27_eval_eligible": False,
            "tiny_fit_ids": split_manifest["tiny_fit_list_row_ids"],
            "hard_negative_manifest_sha256": split_manifest["hard_negative_manifest_sha256"],
            "qualified_hard_negative_spans": split_manifest["qualified_hard_negative_count"],
            "hard_negative_loss_enabled": False,
            "family_ci_gate_feasible": split_manifest["family_ci_gate_feasible"],
            "hard_negative_supervision_gate": split_manifest["hard_negative_supervision_gate"],
            "hard_negative_token_mapping_preflight_passed": split_manifest[
                "hard_negative_token_mapping_preflight_passed"
            ],
            "ranking_calibrated_by_hard_negatives": split_manifest[
                "ranking_calibrated_by_hard_negatives"
            ],
            "unlabeled_candidates_are_negatives": False,
            "ready_to_train": split_manifest["ready_to_train"],
            "training_blockers": split_manifest["training_blockers"],
            "training_executed": False,
            "examples": [asdict(example) for example in examples],
        }
        payload["prepared_payload_sha256"] = canonical_sha256(payload)
        write_json(args.output, payload)
        print(json.dumps({
            "output": str(args.output),
            "train_rows": payload["train_row_count"],
            "phase46_rows": payload["phase46_train_rows"],
            "phase27_rows": payload["phase27_prior_train_rows"],
            "family_ci_gate_feasible": payload["family_ci_gate_feasible"],
            "hard_negative_supervision_gate": payload["hard_negative_supervision_gate"],
            "ready_to_train": payload["ready_to_train"],
            "training_blockers": payload["training_blockers"],
            "training_executed": False,
        }, indent=2, sort_keys=True))
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_frozen_split(manifest, rows)
    if args.command == "prepare-native":
        rights_bytes = args.rights.read_bytes()
        rights = _read_json_or_jsonl(args.rights)
        if isinstance(rights, list):
            rights = {"rows": rights}
        if hashlib.sha256(rights_bytes).hexdigest() != manifest.get("rights_manifest_sha256"):
            raise SystemExit("rights manifest digest differs from frozen split")
        approved = rights_approved_ids(rights)
        train_ids = set(manifest["split_row_ids"]["train"])
        train_families = {family for family, split in manifest["family_to_split"].items() if split == "train"}
        indexed = {row_key(row): row for row in rows}
        if not train_ids.issubset(indexed):
            raise SystemExit("frozen train rows are absent from input")
        prepared = []
        rejected: Counter[str] = Counter()
        for key in sorted(train_ids):
            try:
                example = native_training_example(
                    indexed[key], approved_row_ids=approved, allowed_families=train_families
                )
            except ValueError as exc:
                rejected[str(exc).split(":", 1)[0]] += 1
                continue
            prepared.append(asdict(example))
        write_json(args.output, {
            "schema": "clairlet.phase50.native-supervision.v1",
            "split_manifest_sha256": manifest["manifest_sha256"],
            "rights_manifest_sha256": manifest["rights_manifest_sha256"],
            "rows": prepared,
        })
        print(json.dumps({"prepared_rows": len(prepared), "rejected_rows": sum(rejected.values()), "rejected_reasons": rejected, "families": sorted({row["family"] for row in prepared})}, indent=2, sort_keys=True))
        return
    print(json.dumps({"valid": True, "manifest_sha256": manifest["manifest_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
