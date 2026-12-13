"""Fail-closed historical manifest parsing and evaluation-lineage integrity auditing.

Explicitly supports every historical Clairlet manifest format (including nested
Phase 7 / Phase 8 split objects, Phase 11 / Phase 12 / Phase 13 partition
manifests, flat ID-list JSON files, pilot manifests, and exported SFT/slot JSONLs)
and fails closed on unknown schemas, missing lineage, malformed exclusion
metadata, digest mismatches, unresolved required IDs, or any access to the
sealed canonical `test` split.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clairlet.schemas.canonical import CanonicalRecord, SplitName
from clairlet.schemas.storage import read_dev_records, read_jsonl

FORBIDDEN_TEST_PATTERNS = (
    "test_sft.jsonl",
    "test_distill.jsonl",
    "test_field_level.jsonl",
    "test_head_targets.jsonl",
    "canonical.parquet",
    "canonical.jsonl",
)


class ManifestAuditError(ValueError):
    """Raised whenever a historical manifest is malformed, unknown, incomplete, or unsafe."""


def normalize_doc_text(text: str) -> str:
    """Canonical NFKC + casefold + collapsed-whitespace text fingerprint."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def family_key(record: CanonicalRecord) -> str:
    """Source-qualified schema family identifier."""
    return f"{record.source_dataset}/{record.schema_family}"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _assert_not_sealed_test_path(path: Path) -> None:
    name = path.name
    if name in FORBIDDEN_TEST_PATTERNS or name.startswith("test_"):
        raise ManifestAuditError(
            f"Refusing to access sealed canonical test artifact: {path}"
        )


def _validate_id_list(
    raw: Any,
    *,
    context: str,
    allow_empty: bool = False,
) -> list[str]:
    if not isinstance(raw, list):
        raise ManifestAuditError(f"Expected list of string IDs for {context}, got {type(raw).__name__}")
    if not raw and not allow_empty:
        raise ManifestAuditError(f"Empty ID list in {context} (refusing silent fallback)")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ManifestAuditError(
                f"Malformed ID at index {idx} in {context}: expected non-empty str, got {item!r}"
            )
        out.append(item)
    return out


def parse_nested_split_manifest(
    manifest_path: Path,
    *,
    expected_splits: tuple[str, ...] = ("confirmation", "search", "calibration"),
) -> dict[str, list[str]]:
    """Parse Phase 7 / Phase 8 nested split-object manifests fail-closed.

    Handles split objects of the form:
      { "<split>": { "documents": int, "record_ids": [str, ...] } }
    Rejects missing split keys, non-dict split objects, count mismatches,
    non-string IDs, or any `test` split key.
    """
    _assert_not_sealed_test_path(manifest_path)
    if not manifest_path.is_file():
        raise ManifestAuditError(f"Missing required manifest file: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ManifestAuditError(f"Manifest {manifest_path} must be a JSON object")
    if "test" in data:
        raise ManifestAuditError(f"Manifest {manifest_path} unexpectedly contains 'test' split")
    if data.get("test_split_accessed") is True:
        raise ManifestAuditError(f"Manifest {manifest_path} reports test_split_accessed=True")

    splits: dict[str, list[str]] = {}
    for split_name in expected_splits:
        if split_name not in data:
            raise ManifestAuditError(
                f"Manifest {manifest_path} missing required split key {split_name!r}"
            )
        blob = data[split_name]
        if not isinstance(blob, dict):
            raise ManifestAuditError(
                f"Manifest {manifest_path} split {split_name!r} must be a dict, got {type(blob).__name__}"
            )
        if "record_ids" not in blob:
            raise ManifestAuditError(
                f"Manifest {manifest_path} split {split_name!r} missing 'record_ids'"
            )
        ids = _validate_id_list(
            blob["record_ids"],
            context=f"{manifest_path.name}:{split_name}.record_ids",
        )
        if "documents" in blob:
            expected_docs = blob["documents"]
            if not isinstance(expected_docs, int) or expected_docs != len(ids):
                raise ManifestAuditError(
                    f"Manifest {manifest_path} split {split_name!r} count mismatch: "
                    f"documents={expected_docs!r} vs len(record_ids)={len(ids)}"
                )
        splits[split_name] = ids
    return splits


def parse_flat_id_file(path: Path) -> list[str]:
    """Parse Phase 4 / 5 / 8 flat ID-list JSON files fail-closed."""
    _assert_not_sealed_test_path(path)
    if not path.is_file():
        raise ManifestAuditError(f"Missing required ID file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return _validate_id_list(data, context=path.name)
    if isinstance(data, dict):
        allowed_keys = {"count", "record_ids", "ids", "seed", "notes", "description", "split"}
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            raise ManifestAuditError(
                f"Unknown schema keys in flat ID file {path}: {sorted(unknown)}"
            )
        if "record_ids" in data:
            ids = _validate_id_list(data["record_ids"], context=f"{path.name}:record_ids")
        elif "ids" in data:
            ids = _validate_id_list(data["ids"], context=f"{path.name}:ids")
        else:
            raise ManifestAuditError(f"Flat ID file {path} missing 'record_ids' or 'ids'")
        if "count" in data and data["count"] != len(ids):
            raise ManifestAuditError(
                f"Flat ID file {path} count mismatch: count={data['count']!r} vs len={len(ids)}"
            )
        return ids
    raise ManifestAuditError(
        f"Unsupported JSON structure in {path}: expected list or dict, got {type(data).__name__}"
    )


def parse_partition_manifest(
    manifest_path: Path,
    *,
    repo_root: Path,
    default_partition_dir: Path | None = None,
    verify_sha256: bool = True,
) -> dict[str, list[CanonicalRecord]]:
    """Parse Phase 11 / 12 / 13 partition manifests and verify digests fail-closed."""
    _assert_not_sealed_test_path(manifest_path)
    if not manifest_path.is_file():
        raise ManifestAuditError(f"Missing partition manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ManifestAuditError(f"Partition manifest {manifest_path} must be a JSON object")
    if data.get("test_split_accessed") is not False:
        raise ManifestAuditError(
            f"Partition manifest {manifest_path} must explicitly assert test_split_accessed=False"
        )
    if "partition_sha256" not in data or not isinstance(data["partition_sha256"], dict):
        raise ManifestAuditError(
            f"Partition manifest {manifest_path} missing 'partition_sha256' mapping"
        )
    sha_map: dict[str, str] = data["partition_sha256"]
    if not sha_map:
        raise ManifestAuditError(f"Partition manifest {manifest_path} has empty 'partition_sha256'")

    path_map = data.get("partition_paths")
    if path_map is not None and not isinstance(path_map, dict):
        raise ManifestAuditError(f"Malformed 'partition_paths' in {manifest_path}")

    out: dict[str, list[CanonicalRecord]] = {}
    for split_name, expected_sha in sha_map.items():
        if split_name == "test":
            raise ManifestAuditError(f"Forbidden 'test' partition in {manifest_path}")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ManifestAuditError(
                f"Malformed SHA-256 for {split_name!r} in {manifest_path}: {expected_sha!r}"
            )
        if path_map is not None:
            if split_name not in path_map:
                raise ManifestAuditError(
                    f"Partition {split_name!r} present in partition_sha256 but missing in partition_paths"
                )
            p = Path(path_map[split_name])
            part_path = p if p.is_absolute() else repo_root / p
        elif default_partition_dir is not None:
            part_path = default_partition_dir / f"{split_name}.jsonl"
        else:
            raise ManifestAuditError(
                f"Partition manifest {manifest_path} lacks 'partition_paths' and no default_partition_dir was supplied"
            )
        _assert_not_sealed_test_path(part_path)
        if not part_path.is_file():
            raise ManifestAuditError(f"Missing partition JSONL {part_path} referenced by {manifest_path}")
        if verify_sha256:
            actual_sha = sha256_file(part_path)
            if actual_sha != expected_sha:
                raise ManifestAuditError(
                    f"SHA-256 mismatch for {part_path}: expected {expected_sha}, got {actual_sha}"
                )
        records = read_jsonl(part_path)
        if any(r.split == SplitName.TEST for r in records):
            raise ManifestAuditError(f"Sealed TEST split record detected in {part_path}")
        out[split_name] = records
    return out


def parse_manifest_auto(
    manifest_path: Path,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Dispatch explicit parser by manifest structure; fail closed on any unknown format."""
    _assert_not_sealed_test_path(manifest_path)
    if not manifest_path.is_file():
        raise ManifestAuditError(f"Manifest file does not exist: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"format": "flat_id_list", "splits": {"ids": parse_flat_id_file(manifest_path)}}
    if not isinstance(data, dict):
        raise ManifestAuditError(f"Unsupported top-level JSON type in {manifest_path}")

    keys = set(data.keys())
    if {"confirmation", "search", "calibration"}.issubset(keys):
        return {"format": "nested_split_manifest", "splits": parse_nested_split_manifest(manifest_path)}
    if "partition_sha256" in keys:
        return {
            "format": "partition_manifest",
            "records": parse_partition_manifest(manifest_path, repo_root=repo_root),
        }
    if keys & {"record_ids", "ids"} and keys <= {
        "count",
        "record_ids",
        "ids",
        "seed",
        "notes",
        "description",
        "split",
    }:
        return {"format": "flat_id_dict", "splits": {"ids": parse_flat_id_file(manifest_path)}}
    if "record_ids_sha256" in keys and "documents" in keys:
        if data.get("test_split_accessed") is not False:
            raise ManifestAuditError(f"Pilot manifest {manifest_path} must assert test_split_accessed=False")
        return {
            "format": "hashed_pilot_manifest",
            "documents": int(data["documents"]),
            "record_ids_sha256": str(data["record_ids_sha256"]),
            "unresolved_reason": "Manifest stores only record_ids_sha256 without explicit record_ids list.",
        }
    raise ManifestAuditError(
        f"Unknown historical manifest schema in {manifest_path}: keys={sorted(keys)}"
    )


def extract_user_text_from_sft_prompt(prompt: str) -> str:
    """Extract normalized user document text from an exported ChatML SFT prompt."""
    marker = "<|im_start|>user\n"
    if marker not in prompt:
        raise ManifestAuditError("SFT prompt missing '<|im_start|>user\\n' boundary")
    user_part = prompt.partition(marker)[2].split("<|im_end|>", 1)[0]
    if not user_part.strip() or "<|im_start|>" in user_part:
        raise ManifestAuditError("Malformed user section in SFT prompt")
    doc_only = re.split(r"\nReference date:", user_part, maxsplit=1)[0]
    return normalize_doc_text(doc_only)


@dataclass
class HistoricalLineage:
    """Complete audited historical identity, text, family, and provenance index."""

    record_ids: set[str] = field(default_factory=set)
    document_ids: set[str] = field(default_factory=set)
    normalized_texts: set[str] = field(default_factory=set)
    train_families: set[str] = field(default_factory=set)
    eval_families: set[str] = field(default_factory=set)
    cf_groups: set[str] = field(default_factory=set)
    record_ids_by_source: dict[str, set[str]] = field(default_factory=dict)
    records_by_id: dict[str, CanonicalRecord] = field(default_factory=dict)
    unresolved_provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    audited_sources: list[dict[str, Any]] = field(default_factory=list)
    test_split_accessed: bool = False

    def add_record(self, rec: CanonicalRecord, *, source_label: str, is_train: bool) -> None:
        if rec.split == SplitName.TEST:
            raise ManifestAuditError(f"Sealed TEST record encountered in {source_label}: {rec.record_id}")
        self.record_ids.add(rec.record_id)
        self.document_ids.add(rec.document_id)
        self.normalized_texts.add(normalize_doc_text(rec.document_text))
        self.record_ids_by_source.setdefault(source_label, set()).add(rec.record_id)
        self.records_by_id.setdefault(rec.record_id, rec)
        fk = family_key(rec)
        if is_train:
            self.train_families.add(fk)
        else:
            self.eval_families.add(fk)
        for cf_key in ("cf_group", "cf_group_id"):
            val = rec.provenance.get(cf_key)
            if val:
                self.cf_groups.add(str(val))
        if rec.split_group_id:
            self.cf_groups.add(f"{rec.source_dataset}:{rec.split_group_id}")


def audit_historical_lineage(
    repo_root: Path,
    *,
    include_phase12: bool = True,
    require_all_resolved_manifests: bool = True,
) -> HistoricalLineage:
    """Audit all historical non-test training, search, calibration, confirmation, and SFT artifacts.

    Never reads `data/v5/canonical.*` or `artifacts/test_*.jsonl`.
    Fails closed if any required manifest is missing, malformed, or has unresolved IDs.
    Explicitly records unresolved historical SFT/pilot provenance where original CanonicalRecords
    were not saved to disk.
    """
    lineage = HistoricalLineage(test_split_accessed=False)

    dev_path = repo_root / "data/v5/dev_canonical.parquet"
    if not dev_path.is_file():
        raise ManifestAuditError(f"Missing dev_canonical.parquet at {dev_path}")
    dev_records = read_dev_records(dev_path)
    if any(r.split == SplitName.TEST for r in dev_records):
        raise ManifestAuditError("Sealed TEST split records detected in dev_canonical.parquet")

    dev_by_id: dict[str, CanonicalRecord] = {r.record_id: r for r in dev_records}
    train_dev = [r for r in dev_records if r.split == SplitName.TRAIN]
    for rec in train_dev:
        lineage.add_record(rec, source_label="dev_canonical:train", is_train=True)
    lineage.audited_sources.append(
        {
            "source": "data/v5/dev_canonical.parquet:train",
            "role": "train",
            "records": len(train_dev),
            "resolved": len(train_dev),
        }
    )

    # 1. Phase 7 authored unseen-schema confirm + mined train JSONL
    direct_jsonl_sources: list[tuple[str, str, bool]] = [
        ("artifacts/phase7_cache/unseen_schema_confirm.jsonl", "p7_authored_confirm", False),
        ("artifacts/phase7_cache/p7d_mined_train.jsonl", "p7d_mined_train", True),
        ("artifacts/phase8_cache/p8a_mined_train_errors.jsonl", "p8a_mined_train", True),
    ]
    for rel, label, is_train in direct_jsonl_sources:
        path = repo_root / rel
        if not path.is_file():
            raise ManifestAuditError(f"Missing required historical JSONL: {path}")
        recs = read_jsonl(path)
        for rec in recs:
            lineage.add_record(rec, source_label=label, is_train=is_train)
            dev_by_id.setdefault(rec.record_id, rec)
        lineage.audited_sources.append(
            {"source": rel, "role": "train" if is_train else "eval", "records": len(recs), "resolved": len(recs)}
        )

    # 2. Phase 8 partition files + nested manifest
    p8_manifest = repo_root / "artifacts/phase8_confirmation_manifest.json"
    p8_splits = parse_nested_split_manifest(p8_manifest)
    for split_name in ("search", "calibration", "confirmation"):
        p8_jsonl = repo_root / f"artifacts/phase8_cache/partitions/{split_name}.jsonl"
        if not p8_jsonl.is_file():
            raise ManifestAuditError(f"Missing Phase 8 partition file: {p8_jsonl}")
        recs = read_jsonl(p8_jsonl)
        for rec in recs:
            lineage.add_record(rec, source_label=f"p8_{split_name}", is_train=False)
            dev_by_id.setdefault(rec.record_id, rec)
        unresolved = [rid for rid in p8_splits[split_name] if rid not in dev_by_id]
        if unresolved and require_all_resolved_manifests:
            raise ManifestAuditError(
                f"Unresolved required IDs in {p8_manifest.name}:{split_name}: {len(unresolved)}"
            )
        for rid in p8_splits[split_name]:
            if rid in dev_by_id:
                lineage.add_record(dev_by_id[rid], source_label=f"p8_{split_name}", is_train=False)
        lineage.audited_sources.append(
            {
                "source": f"artifacts/phase8_confirmation_manifest.json:{split_name}",
                "role": split_name,
                "records": len(p8_splits[split_name]),
                "resolved": len(p8_splits[split_name]) - len(unresolved),
            }
        )

    # 3. Phase 7 nested confirmation manifest (reproducing & fixing the Phase 12 bug!)
    p7_manifest = repo_root / "artifacts/phase7_confirmation_manifest.json"
    p7_splits = parse_nested_split_manifest(p7_manifest)
    for split_name, ids in p7_splits.items():
        unresolved = [rid for rid in ids if rid not in dev_by_id]
        if unresolved and require_all_resolved_manifests:
            raise ManifestAuditError(
                f"Unresolved required IDs in {p7_manifest.name}:{split_name}: {unresolved[:5]}"
            )
        for rid in ids:
            lineage.record_ids.add(rid)
            lineage.record_ids_by_source.setdefault(f"p7_{split_name}", set()).add(rid)
            if rid in dev_by_id:
                lineage.add_record(dev_by_id[rid], source_label=f"p7_{split_name}", is_train=False)
        lineage.audited_sources.append(
            {
                "source": f"artifacts/phase7_confirmation_manifest.json:{split_name}",
                "role": split_name,
                "records": len(ids),
                "resolved": len(ids) - len(unresolved),
            }
        )

    # 4. Flat historical eval ID manifests (Phases 4, 5, 8 probe)
    flat_eval_files = [
        ("artifacts/phase4_val_eval_50_ids.json", "p4_val_50"),
        ("artifacts/phase4_val_eval_ids.json", "p4_val_150"),
        ("artifacts/phase5_val_benchmark_ids.json", "p5_val_120"),
        ("artifacts/phase5_forge_v2_challenge_ids.json", "p5_forge_challenge"),
        ("artifacts/phase8_cache/kernel_2b_probe/probe_ids.json", "p8_kernel_probe"),
    ]
    for rel, label in flat_eval_files:
        path = repo_root / rel
        if not path.is_file():
            raise ManifestAuditError(f"Missing historical ID manifest: {path}")
        ids = parse_flat_id_file(path)
        unresolved = [rid for rid in ids if rid not in dev_by_id]
        if unresolved:
            # Record unresolved IDs explicitly (e.g., Phase 4/5 v4 IDs superseded in v5)
            lineage.unresolved_provenance[label] = {
                "path": rel,
                "total_ids": len(ids),
                "resolved_ids": len(ids) - len(unresolved),
                "unresolved_ids_count": len(unresolved),
                "sample_unresolved": unresolved[:5],
            }
        for rid in ids:
            lineage.record_ids.add(rid)
            lineage.record_ids_by_source.setdefault(label, set()).add(rid)
            if rid in dev_by_id:
                lineage.add_record(dev_by_id[rid], source_label=label, is_train=False)
        lineage.audited_sources.append(
            {
                "source": rel,
                "role": "eval",
                "records": len(ids),
                "resolved": len(ids) - len(unresolved),
            }
        )

    # 5. Phase 10 pilot manifest (hash-only provenance recorded explicitly)
    p10_manifest = repo_root / "artifacts/phase10_pilot_manifest.json"
    p10_parsed = parse_manifest_auto(p10_manifest, repo_root=repo_root)
    lineage.unresolved_provenance["p10_pilot_manifest"] = {
        "path": "artifacts/phase10_pilot_manifest.json",
        "documents": p10_parsed["documents"],
        "record_ids_sha256": p10_parsed["record_ids_sha256"],
        "reason": p10_parsed["unresolved_reason"],
    }
    lineage.audited_sources.append(
        {
            "source": "artifacts/phase10_pilot_manifest.json",
            "role": "train_pilot",
            "records": p10_parsed["documents"],
            "resolved": 0,
            "note": "hashed_only_subset_of_dev_train",
        }
    )

    # 6. Phase 11 partitions manifest (train, search, calibration, fresh_confirmation)
    p11_manifest = repo_root / "artifacts/phase11_partitions_manifest.json"
    p11_parts = parse_partition_manifest(
        p11_manifest,
        repo_root=repo_root,
        default_partition_dir=repo_root / "artifacts/phase11_cache/partitions",
    )
    for split_name, recs in p11_parts.items():
        is_train = split_name == "train"
        for rec in recs:
            lineage.add_record(rec, source_label=f"p11_{split_name}", is_train=is_train)
            dev_by_id.setdefault(rec.record_id, rec)
        lineage.audited_sources.append(
            {
                "source": f"artifacts/phase11_partitions_manifest.json:{split_name}",
                "role": split_name,
                "records": len(recs),
                "resolved": len(recs),
            }
        )

    # 7. Phase 12 partitions manifest (now classified as historical development!)
    if include_phase12:
        p12_manifest = repo_root / "artifacts/phase12_partitions_manifest.json"
        p12_parts = parse_partition_manifest(p12_manifest, repo_root=repo_root)
        for split_name, recs in p12_parts.items():
            for rec in recs:
                lineage.add_record(rec, source_label=f"p12_{split_name}", is_train=False)
                dev_by_id.setdefault(rec.record_id, rec)
            lineage.audited_sources.append(
                {
                    "source": f"artifacts/phase12_partitions_manifest.json:{split_name}",
                    "role": f"historical_p12_{split_name}",
                    "records": len(recs),
                    "resolved": len(recs),
                }
            )

        # Phase 12 slot training manifest & files
        p12_slot_manifest = repo_root / "artifacts/phase12_slot_train_manifest.json"
        if not p12_slot_manifest.is_file():
            raise ManifestAuditError(f"Missing Phase 12 slot train manifest: {p12_slot_manifest}")
        slot_meta = json.loads(p12_slot_manifest.read_text(encoding="utf-8"))
        if slot_meta.get("test_split_accessed") is not False:
            raise ManifestAuditError("phase12_slot_train_manifest must assert test_split_accessed=False")
        for role, expected_sha in slot_meta["sha256"].items():
            slot_path = repo_root / slot_meta["paths"][role]
            if not slot_path.is_file():
                raise ManifestAuditError(f"Missing Phase 12 slot file: {slot_path}")
            if sha256_file(slot_path) != expected_sha:
                raise ManifestAuditError(f"SHA-256 mismatch for {slot_path}")
            row_count = 0
            resolved_count = 0
            with slot_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    row_count += 1
                    rid = obj["record_id"]
                    did = obj["document_id"]
                    lineage.record_ids.add(rid)
                    lineage.document_ids.add(did)
                    lineage.record_ids_by_source.setdefault(f"p12_slot_{role}", set()).add(rid)
                    if "prompt" in obj:
                        lineage.normalized_texts.add(extract_user_text_from_sft_prompt(obj["prompt"]))
                    elif "document_text" in obj:
                        lineage.normalized_texts.add(normalize_doc_text(obj["document_text"]))
                    if rid in dev_by_id:
                        resolved_count += 1
                        lineage.train_families.add(family_key(dev_by_id[rid]))
                    elif "source_dataset" in obj and "schema_family" in obj:
                        lineage.train_families.add(f"{obj['source_dataset']}/{obj['schema_family']}")
            lineage.audited_sources.append(
                {
                    "source": slot_meta["paths"][role],
                    "role": f"p12_slot_{role}",
                    "records": row_count,
                    "resolved": resolved_count,
                }
            )

    # 8. Exported SFT JSONL files (including corrective & counterfactual mixes)
    sft_files = [
        ("artifacts/train_verified_sft.jsonl", "v4_verified_sft", True),
        ("artifacts/v5/train_verified_audited_sft.jsonl", "v5_audited_sft", True),
        ("artifacts/phase7_cache/p7d_corrective_mix_sft.jsonl", "p7d_corrective_sft", True),
        ("artifacts/phase7_cache/p7d_ordinary_control_sft.jsonl", "p7d_control_sft", True),
        ("artifacts/phase8_cache/p8c_corrective_mix_sft.jsonl", "p8c_corrective_sft", True),
        ("artifacts/phase8_cache/p8b_ordinary_control_sft.jsonl", "p8b_control_sft", True),
        ("artifacts/phase7_cache/p7d_search_val_sft.jsonl", "p7d_search_sft", False),
        ("artifacts/phase8_cache/partitions/search_sft.jsonl", "p8_search_sft", False),
    ]
    for rel, label, is_train in sft_files:
        path = repo_root / rel
        if not path.is_file():
            raise ManifestAuditError(f"Missing required exported SFT file: {path}")
        total_rows = 0
        resolved_rows = 0
        unresolved_ids: list[str] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                total_rows += 1
                if row.get("split") == "test":
                    raise ManifestAuditError(f"Sealed test split row detected in {path}")
                rid = str(row["record_id"])
                did = str(row["document_id"])
                lineage.record_ids.add(rid)
                lineage.document_ids.add(did)
                lineage.record_ids_by_source.setdefault(label, set()).add(rid)
                lineage.normalized_texts.add(extract_user_text_from_sft_prompt(row["prompt"]))
                if rid in dev_by_id:
                    resolved_rows += 1
                    fk = family_key(dev_by_id[rid])
                    if is_train:
                        lineage.train_families.add(fk)
                    else:
                        lineage.eval_families.add(fk)
                else:
                    unresolved_ids.append(rid)
        if unresolved_ids:
            lineage.unresolved_provenance[label] = {
                "path": rel,
                "total_rows": total_rows,
                "resolved_rows": resolved_rows,
                "unresolved_family_metadata_rows": len(unresolved_ids),
                "direct_id_and_prompt_text_indexed": True,
                "sample_unresolved_ids": unresolved_ids[:5],
            }
        lineage.audited_sources.append(
            {
                "source": rel,
                "role": "train_sft" if is_train else "eval_sft",
                "records": total_rows,
                "resolved": resolved_rows,
                "unresolved_family_rows": len(unresolved_ids),
            }
        )

    return lineage


def check_cohort_isolation(
    partitions: dict[str, list[CanonicalRecord]],
    lineage: HistoricalLineage,
    *,
    fail_on_overlap: bool = True,
) -> dict[str, Any]:
    """Verify strict document, text, family, and counterfactual-group isolation."""
    violations: list[str] = []
    seen_ids: dict[str, str] = {}
    seen_doc_ids: dict[str, str] = {}
    seen_texts: dict[str, str] = {}
    seen_families: dict[str, str] = {}
    cf_group_splits: dict[str, set[str]] = {}

    hist_id_hits: dict[str, list[str]] = {}
    hist_doc_hits: dict[str, list[str]] = {}
    hist_text_hits: dict[str, list[str]] = {}
    train_fam_hits: dict[str, list[str]] = {}
    eval_fam_hits: dict[str, list[str]] = {}
    hist_cf_hits: dict[str, list[str]] = {}

    for split_name, records in partitions.items():
        if split_name == "test":
            violations.append("Forbidden partition name 'test'")
        for rec in records:
            if rec.split == SplitName.TEST:
                violations.append(f"Sealed TEST record in {split_name}: {rec.record_id}")
            if rec.record_id in lineage.record_ids:
                hist_id_hits.setdefault(split_name, []).append(rec.record_id)
            if rec.document_id in lineage.document_ids:
                hist_doc_hits.setdefault(split_name, []).append(rec.document_id)
            nt = normalize_doc_text(rec.document_text)
            if nt in lineage.normalized_texts:
                hist_text_hits.setdefault(split_name, []).append(rec.record_id)
            fk = family_key(rec)
            if fk in lineage.train_families:
                train_fam_hits.setdefault(split_name, []).append(fk)
            if fk in lineage.eval_families:
                eval_fam_hits.setdefault(split_name, []).append(fk)

            # Pairwise disjointness across new splits
            if rec.record_id in seen_ids:
                violations.append(
                    f"Duplicate record_id {rec.record_id} across {seen_ids[rec.record_id]} and {split_name}"
                )
            seen_ids[rec.record_id] = split_name

            if rec.document_id in seen_doc_ids:
                violations.append(
                    f"Duplicate document_id {rec.document_id} across {seen_doc_ids[rec.document_id]} and {split_name}"
                )
            seen_doc_ids[rec.document_id] = split_name

            if nt in seen_texts:
                violations.append(
                    f"Duplicate normalized text for {rec.record_id} across {seen_texts[nt]} and {split_name}"
                )
            seen_texts[nt] = split_name

            if fk in seen_families and seen_families[fk] != split_name:
                violations.append(
                    f"Family {fk} appears in both {seen_families[fk]} and {split_name}"
                )
            seen_families[fk] = split_name

            cf_gid = rec.provenance.get("cf_group") or rec.provenance.get("cf_group_id")
            if cf_gid:
                cf_str = str(cf_gid)
                cf_group_splits.setdefault(cf_str, set()).add(split_name)
                if cf_str in lineage.cf_groups:
                    hist_cf_hits.setdefault(split_name, []).append(cf_str)

    split_cf_groups = {gid: sorted(s) for gid, s in cf_group_splits.items() if len(s) != 1}
    if split_cf_groups:
        violations.append(f"Counterfactual groups split across partitions: {split_cf_groups}")
    if hist_id_hits:
        violations.append(f"Historical record_id overlap: { {k: len(v) for k, v in hist_id_hits.items()} }")
    if hist_doc_hits:
        violations.append(f"Historical document_id overlap: { {k: len(v) for k, v in hist_doc_hits.items()} }")
    if hist_text_hits:
        violations.append(f"Historical normalized-text overlap: { {k: len(v) for k, v in hist_text_hits.items()} }")
    if train_fam_hits:
        violations.append(f"Historical train-family overlap: { {k: sorted(set(v)) for k, v in train_fam_hits.items()} }")
    if hist_cf_hits:
        violations.append(f"Historical counterfactual-group overlap: { {k: sorted(set(v)) for k, v in hist_cf_hits.items()} }")

    report = {
        "passed": not violations,
        "violations": violations,
        "record_id_overlap_with_history": {k: len(v) for k, v in hist_id_hits.items()},
        "document_id_overlap_with_history": {k: len(v) for k, v in hist_doc_hits.items()},
        "normalized_text_overlap_with_history": {k: len(v) for k, v in hist_text_hits.items()},
        "train_family_overlap_with_history": {k: sorted(set(v)) for k, v in train_fam_hits.items()},
        "eval_family_overlap_with_history": {k: sorted(set(v)) for k, v in eval_fam_hits.items()},
        "cf_group_overlap_with_history": {k: sorted(set(v)) for k, v in hist_cf_hits.items()},
        "split_counterfactual_groups": split_cf_groups,
    }
    if fail_on_overlap and violations:
        raise ManifestAuditError("Cohort isolation failed: " + "; ".join(violations))
    return report
