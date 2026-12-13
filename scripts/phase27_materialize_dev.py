"""Materialize only the metadata-locked Phase27 synthetic development families.

The first pass projects family_key only. The second pass decodes answer-bearing
fields solely for the 30 unallocated families already fixed in the metadata lock.
No natural or Phase26 protected rows are opened.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from phase26_freeze_natural_eval import _metadata_object, _row_membership_digest  # noqa: E402
from phase27_eval_contract import contract_dict, validate_contract  # noqa: E402
from phase27_metadata_lock import (  # noqa: E402
    LOCK_DOMAIN,
    canonical_sha,
    digest_sorted,
    read_allowlisted_rows,
    sha256_file,
)

P19_MANIFEST = ROOT / "artifacts/phase19_eval_manifest.json"
P19_ROWS = ROOT / "data/phase19/eval/synthetic_unseen_family_eval.jsonl"
P25_MANIFEST = ROOT / "artifacts/phase25_eval_manifest.json"
DEFAULT_LOCK = ROOT / "artifacts/phase27_synthetic_dev_lock.json"
DEFAULT_ROWS = ROOT / "data/phase27/synthetic_dev.jsonl"
DEFAULT_MANIFEST = ROOT / "data/phase27/materialization_manifest.json"

ROW_KEYS = {
    "family_key", "document_id", "record_id", "source_record_id", "counterfactual_group",
    "counterfactual_role", "counterfactual_expected_delta", "field_name", "field_type",
    "field_instructions", "field_spec", "language", "source_dataset", "source_family",
    "source_revision", "source_split", "source_license", "commercial_allowed",
    "redistribution_allowed", "document_text", "reference_date", "document_genre",
    "schema_family", "expected_status", "expected_value", "accepted_alternatives",
    "evidence_spans", "reservoir_category", "admission_tier", "verification_tier",
}
REQUIRED_ROW_KEYS = {
    "family_key", "document_id", "record_id", "source_record_id", "field_name",
    "field_type", "field_spec", "language", "source_dataset", "document_text", "expected_status",
}


def _lock_digest(lock: dict[str, Any]) -> str:
    core = {key: value for key, value in lock.items() if key != "lock_sha256"}
    payload = json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(LOCK_DOMAIN + payload.encode("utf-8")).hexdigest()


def read_lock(path: Path) -> dict[str, Any]:
    validate_contract()
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("schema_version") != "phase27-synthetic-metadata-lock-v1":
        raise ValueError("unsupported Phase27 metadata lock schema")
    if lock.get("lock_sha256") != _lock_digest(lock):
        raise ValueError("Phase27 metadata lock digest mismatch")
    if lock.get("contract_sha256") != canonical_sha(contract_dict()):
        raise ValueError("Phase27 contract does not match the cohort lock")
    if lock.get("status") != "membership_and_protocol_frozen_rows_hash_pending":
        raise ValueError("Materializer requires an unbound metadata-only Phase27 lock")
    if lock.get("scoring_ready") is not False:
        raise ValueError("Phase27 rows must not be materialized after scoring is enabled")
    if lock.get("source", {}).get("path") != P19_ROWS.relative_to(ROOT).as_posix():
        raise ValueError("Phase27 lock binds a different Phase19 source inventory")
    if sha256_file(P19_MANIFEST) != lock.get("source", {}).get("phase19_manifest_sha256"):
        raise ValueError("Phase19 source manifest changed since the metadata lock")
    if lock.get("membership", {}).get("families") != 30:
        raise ValueError("Phase27 lock does not bind all 30 unallocated source families")
    if lock.get("runtime_contract_hashes", {}).get("phase27_materializer_sha256") != sha256_file(Path(__file__).resolve()):
        raise ValueError("Phase27 materializer differs from the frozen metadata lock")
    return lock


def selected_family_keys(lock: dict[str, Any]) -> set[str]:
    """Reconstruct the selected families from P19 identities and P25 exclusions."""
    p19 = json.loads(P19_MANIFEST.read_text(encoding="utf-8"))
    p25 = json.loads(P25_MANIFEST.read_text(encoding="utf-8"))
    partition = p19["partitions"]["synthetic_unseen_family_eval"]
    if partition.get("sha256") != lock["source"]["phase19_declared_source_sha256"]:
        raise ValueError("Phase19 synthetic source declaration differs from the lock")
    verify_source_bytes(P19_ROWS, str(partition.get("sha256", "")))
    family_rows = read_allowlisted_rows(P19_ROWS, {"family_key"})
    families = {str(row["family_key"]) for row in family_rows if row.get("family_key")}
    if len(families) != int(partition["unique_families"]):
        raise ValueError("Phase19 synthetic family count differs from the source manifest")
    excluded = {
        str(family)
        for group in p25.get("synthetic_family_allocation", {}).values()
        for family in group
    }
    selected = families - excluded
    if digest_sorted(selected) != lock["membership"]["family_membership_sha256"]:
        raise ValueError("Reconstructed Phase27 family identities differ from the metadata lock")
    return selected


def verify_source_bytes(path: Path, declared_sha256: str) -> str:
    observed = sha256_file(path)
    if not declared_sha256 or observed != declared_sha256:
        raise ValueError("Phase19 synthetic source bytes differ from the declared partition hash")
    return observed


def read_selected_rows(lock: dict[str, Any]) -> list[dict[str, Any]]:
    selected = selected_family_keys(lock)
    rows: list[dict[str, Any]] = []
    with P19_ROWS.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            identity = _metadata_object(line, {"family_key"})
            family = str(identity.get("family_key") or "")
            if family not in selected:
                continue
            row = _metadata_object(line, ROW_KEYS)
            missing = sorted(REQUIRED_ROW_KEYS - set(row))
            if missing:
                raise ValueError(f"Selected Phase27 source row {line_number} lacks required keys")
            if not isinstance(row["field_spec"], dict):
                raise ValueError(f"Selected Phase27 source row {line_number} has invalid field_spec")
            if not isinstance(row["document_text"], str) or not row["document_text"]:
                raise ValueError(f"Selected Phase27 source row {line_number} has empty text")
            rows.append(row)
    if len(rows) != int(lock["membership"]["field_rows"]):
        raise ValueError("Materialized Phase27 row count differs from the frozen lock")
    if _row_membership_digest(rows) != lock["membership"]["row_membership_sha256"]:
        raise ValueError("Materialized Phase27 row identities differ from the frozen lock")
    return sorted(rows, key=lambda row: (str(row["document_id"]), str(row["record_id"]), str(row["field_name"])))


def bind_rows_sha256(
    *, lock_path: Path, manifest_path: Path, rows_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind a materialized row hash after confirming its identity provenance."""
    lock = read_lock(lock_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows_hash = sha256_file(rows_path)
    if manifest.get("schema_version") != "phase27-synthetic-dev-materialization-v1":
        raise ValueError("unexpected Phase27 materialization manifest schema")
    if manifest.get("membership_lock_sha256") != lock["lock_sha256"]:
        raise ValueError("Materialization manifest was not produced from this metadata lock")
    if manifest.get("rows_sha256") != rows_hash:
        raise ValueError("Materialization rows hash differs from its manifest")
    if any(
        manifest.get("membership", {}).get(key) != value
        for key, value in lock["membership"].items()
        if key in manifest.get("membership", {})
    ) or any(key not in lock["membership"] for key in manifest.get("membership", {})):
        raise ValueError("Materialization manifest membership differs from the lock")
    lock["rows_binding"] = {
        "phase27_rows_path": rows_path.relative_to(ROOT).as_posix(),
        "phase27_rows_sha256": rows_hash,
        "materialization_manifest_path": manifest_path.relative_to(ROOT).as_posix(),
        "materialization_manifest_sha256": sha256_file(manifest_path),
        "membership_lock_sha256": lock["lock_sha256"],
        "materializer_sha256": sha256_file(Path(__file__).resolve()),
        "status": "bound_after_metadata_membership_lock",
        "scorer_must_verify_hash_before_decoding_rows": True,
    }
    lock["status"] = "membership_protocol_and_rows_frozen"
    lock["scoring_ready"] = True
    lock["lock_sha256"] = _lock_digest(lock)
    _atomic_write(lock_path, json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return lock, manifest


def _atomic_write(path: Path, content: str) -> None:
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


def materialize(
    *, lock_path: Path = DEFAULT_LOCK, rows_path: Path = DEFAULT_ROWS, manifest_path: Path = DEFAULT_MANIFEST
) -> dict[str, Any]:
    lock = read_lock(lock_path)
    rows = read_selected_rows(lock)
    if rows_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase27 cohort materialization")
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    temp_rows = rows_path.with_name(f".{rows_path.name}.phase27-tmp")
    temp_manifest = manifest_path.with_name(f".{manifest_path.name}.phase27-tmp")
    if temp_rows.exists() or temp_manifest.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase27 temporary materialization")
    _atomic_write(temp_rows, serialized)
    rows_hash = sha256_file(temp_rows)
    selected_families = {str(row["family_key"]) for row in rows}
    documents = {str(row["document_id"]) for row in rows}
    membership = {
        key: lock["membership"][key]
        for key in (
            "families", "documents", "field_rows", "family_membership_sha256",
            "row_membership_sha256", "field_type_counts", "language_counts", "source_counts",
        )
    }
    manifest = {
        "schema_version": "phase27-synthetic-dev-materialization-v1",
        "cohort": "phase27_synthetic_dev_exploratory",
        "exploratory_synthetic_only": True,
        "natural_rows_materialized": False,
        "phase26_confirmation_or_reserve_payload_read": False,
        "canonical_test_accessed": False,
        "phase25_prediction_values_decoded": False,
        "membership_lock_sha256": lock["lock_sha256"],
        "materializer_sha256": sha256_file(Path(__file__).resolve()),
        "source_manifest_sha256": lock["source"]["phase19_manifest_sha256"],
        "source_inventory_sha256_declared": lock["source"]["phase19_declared_source_sha256"],
        "selected_family_count": len(selected_families),
        "selected_document_count": len(documents),
        "selected_row_count": len(rows),
        "membership": membership,
        "rows_path": rows_path.relative_to(ROOT).as_posix(),
        "rows_sha256": rows_hash,
        "source_answer_fields_decoded_only_for_selected_families": True,
        "unselected_family_payloads_decoded": False,
    }
    _atomic_write(temp_manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    try:
        os.replace(temp_rows, rows_path)
        os.replace(temp_manifest, manifest_path)
        final_lock, final_manifest = bind_rows_sha256(
            lock_path=lock_path,
            manifest_path=manifest_path,
            rows_path=rows_path,
        )
    except Exception:
        rows_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        temp_rows.unlink(missing_ok=True)
        temp_manifest.unlink(missing_ok=True)
        raise
    return {
        "rows_path": rows_path,
        "rows_sha256": rows_hash,
        "families": final_manifest["selected_family_count"],
        "documents": final_manifest["selected_document_count"],
        "rows": final_manifest["selected_row_count"],
        "lock_sha256": final_lock["lock_sha256"],
        "scoring_ready": final_lock["scoring_ready"],
    }


def main() -> None:
    result = materialize()
    print(
        json.dumps(
            {
                "rows_path": result["rows_path"].relative_to(ROOT).as_posix(),
                "rows_sha256": result["rows_sha256"],
                "families": result["families"],
                "documents": result["documents"],
                "rows": result["rows"],
                "lock_sha256": result["lock_sha256"],
                "scoring_ready": result["scoring_ready"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
