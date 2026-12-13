"""Regression and fail-closed unit tests for historical manifest parsing & lineage auditing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clairlet.research.manifest_audit import (
    HistoricalLineage,
    ManifestAuditError,
    audit_historical_lineage,
    check_cohort_isolation,
    parse_flat_id_file,
    parse_manifest_auto,
    parse_nested_split_manifest,
    parse_partition_manifest,
)
from clairlet.schemas.canonical import CanonicalRecord, FieldLabel, FieldSpec, FieldType, SplitName
from clairlet.schemas.storage import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_record(
    rec_id: str,
    *,
    doc_id: str | None = None,
    text: str = "Invoice INV-100 dated 2026-03-01.",
    family: str = "fresh_family",
    split: SplitName = SplitName.VALIDATION,
    cf_group: str | None = None,
) -> CanonicalRecord:
    prov = {"cf_group": cf_group} if cf_group else {}
    return CanonicalRecord(
        record_id=rec_id,
        document_id=doc_id or f"doc_{rec_id}",
        source_dataset="clairlet/test_unit",
        source_record_id=rec_id,
        source_revision="v1",
        source_license="Apache-2.0",
        document_text=text,
        schema_family=family,
        fields={"invoice_id": FieldSpec(name="invoice_id", type=FieldType.TEXT)},
        verified_labels={"invoice_id": FieldLabel(value="INV-100")},
        split=split,
        provenance=prov,
    )


def test_reproduces_phase12_nested_manifest_bug_and_catches_14_reused_docs() -> None:
    """Phase 7 confirmation manifest uses nested split objects; parser must recover all 500 IDs
    and catch the exact 14 Phase 7 documents reused in Phase 12 confirmation."""
    p7_path = REPO_ROOT / "artifacts/phase7_confirmation_manifest.json"
    if not p7_path.is_file():
        pytest.skip("Phase 7 manifest not present")

    splits = parse_nested_split_manifest(p7_path)
    assert len(splits["confirmation"]) == 160
    assert len(splits["search"]) == 100
    assert len(splits["calibration"]) == 240
    all_p7 = set(splits["confirmation"]) | set(splits["search"]) | set(splits["calibration"])
    assert len(all_p7) == 500

    p12_conf_path = REPO_ROOT / "artifacts/phase12_cache/partitions/fresh_confirmation.jsonl"
    if p12_conf_path.is_file():
        p12_conf = read_jsonl(p12_conf_path)
        p12_ids = {r.record_id for r in p12_conf}
        assert len(p12_ids & set(splits["confirmation"])) == 11
        assert len(p12_ids & set(splits["search"])) == 3
        assert len(p12_ids & all_p7) == 14


def test_nested_manifest_fails_closed_on_missing_or_malformed_fields(tmp_path: Path) -> None:
    # Missing required split key
    bad_missing = tmp_path / "missing.json"
    bad_missing.write_text(json.dumps({"confirmation": {"documents": 1, "record_ids": ["a"]}}))
    with pytest.raises(ManifestAuditError, match="missing required split key"):
        parse_nested_split_manifest(bad_missing)

    # Top-level flat keys (Phase 12 bug format) rejected by nested parser
    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(
        json.dumps({"confirmation": ["a"], "search": ["b"], "calibration": ["c"]})
    )
    with pytest.raises(ManifestAuditError, match="must be a dict"):
        parse_nested_split_manifest(wrong_shape)

    # Count mismatch
    bad_count = tmp_path / "count.json"
    bad_count.write_text(
        json.dumps(
            {
                "confirmation": {"documents": 2, "record_ids": ["a"]},
                "search": {"documents": 1, "record_ids": ["b"]},
                "calibration": {"documents": 1, "record_ids": ["c"]},
            }
        )
    )
    with pytest.raises(ManifestAuditError, match="count mismatch"):
        parse_nested_split_manifest(bad_count)

    # Non-string ID
    bad_id = tmp_path / "bad_id.json"
    bad_id.write_text(
        json.dumps(
            {
                "confirmation": {"documents": 1, "record_ids": [123]},
                "search": {"documents": 1, "record_ids": ["b"]},
                "calibration": {"documents": 1, "record_ids": ["c"]},
            }
        )
    )
    with pytest.raises(ManifestAuditError, match="Malformed ID"):
        parse_nested_split_manifest(bad_id)


def test_auto_parser_fails_closed_on_unknown_schema(tmp_path: Path) -> None:
    unknown = tmp_path / "mystery.json"
    unknown.write_text(json.dumps({"foo": [1, 2, 3], "bar": "baz"}))
    with pytest.raises(ManifestAuditError, match="Unknown historical manifest schema"):
        parse_manifest_auto(unknown, repo_root=tmp_path)


def test_flat_id_file_rejects_unknown_keys_and_bad_count(tmp_path: Path) -> None:
    bad = tmp_path / "ids.json"
    bad.write_text(json.dumps({"record_ids": ["a"], "unexpected_key": True}))
    with pytest.raises(ManifestAuditError, match="Unknown schema keys"):
        parse_flat_id_file(bad)

    bad_count = tmp_path / "ids_count.json"
    bad_count.write_text(json.dumps({"count": 5, "record_ids": ["a"]}))
    with pytest.raises(ManifestAuditError, match="count mismatch"):
        parse_flat_id_file(bad_count)


def test_partition_manifest_fails_closed_on_digest_or_test_split(tmp_path: Path) -> None:
    part = tmp_path / "search.jsonl"
    rec = _make_record("r1", split=SplitName.VALIDATION)
    part.write_text(rec.model_dump_json() + "\n", encoding="utf-8")

    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps(
            {
                "test_split_accessed": False,
                "partition_paths": {"search": str(part)},
                "partition_sha256": {"search": "0" * 64},
            }
        )
    )
    with pytest.raises(ManifestAuditError, match="SHA-256 mismatch"):
        parse_partition_manifest(manifest, repo_root=tmp_path)

    # Reject missing test_split_accessed=False
    manifest.write_text(
        json.dumps({"partition_paths": {"search": str(part)}, "partition_sha256": {"search": "0" * 64}})
    )
    with pytest.raises(ManifestAuditError, match="test_split_accessed=False"):
        parse_partition_manifest(manifest, repo_root=tmp_path)

    # Reject sealed test filename
    forbidden = tmp_path / "test_sft.jsonl"
    forbidden.write_text("{}\n")
    with pytest.raises(ManifestAuditError, match="sealed canonical test"):
        parse_manifest_auto(forbidden, repo_root=tmp_path)


def test_check_cohort_isolation_catches_all_leak_dimensions() -> None:
    lineage = HistoricalLineage()
    hist_rec = _make_record(
        "hist_1",
        doc_id="doc_hist_1",
        text="Exact historical text.",
        family="seen_train_fam",
        cf_group="cf_old",
    )
    lineage.add_record(hist_rec, source_label="train", is_train=True)

    # Clean cohort passes
    clean = {
        "search": [_make_record("s1", text="Fresh search doc", family="fam_s")],
        "confirmation": [_make_record("c1", text="Fresh confirm doc", family="fam_c")],
    }
    res = check_cohort_isolation(clean, lineage, fail_on_overlap=True)
    assert res["passed"] is True

    # Normalized text leak caught
    leaked_text = {
        "confirmation": [_make_record("c2", text="  exact   HISTORICAL text. ", family="fam_c")]
    }
    with pytest.raises(ManifestAuditError, match="normalized-text overlap"):
        check_cohort_isolation(leaked_text, lineage, fail_on_overlap=True)

    # Split counterfactual group caught
    split_cf = {
        "search": [_make_record("s2", text="Doc A", family="fam_s", cf_group="g1")],
        "confirmation": [_make_record("c3", text="Doc B", family="fam_c", cf_group="g1")],
    }
    with pytest.raises(ManifestAuditError, match="split across partitions"):
        check_cohort_isolation(split_cf, lineage, fail_on_overlap=True)

    # Sealed test record caught
    test_rec = {"confirmation": [_make_record("t1", text="Doc T", family="fam_t", split=SplitName.TEST)]}
    with pytest.raises(ManifestAuditError, match="Sealed TEST record"):
        check_cohort_isolation(test_rec, lineage, fail_on_overlap=True)


def test_full_repo_lineage_audit_succeeds_without_touching_test() -> None:
    required_manifests = (
        REPO_ROOT / "data/v5/dev_canonical.parquet",
        REPO_ROOT / "artifacts/phase8_confirmation_manifest.json",
    )
    if not all(path.is_file() for path in required_manifests):
        pytest.skip("private lineage inputs are not part of the source release")
    lineage = audit_historical_lineage(REPO_ROOT, include_phase12=True)
    assert lineage.test_split_accessed is False
    assert len(lineage.record_ids) > 10_000
    assert len(lineage.record_ids_by_source["p7_confirmation"]) == 160
    assert len(lineage.record_ids_by_source["p7_search"]) == 100
    assert len(lineage.record_ids_by_source["p7_calibration"]) == 240
    # Unresolved historical provenance must be explicitly surfaced, never silently dropped
    assert "p7d_corrective_sft" in lineage.unresolved_provenance
    assert "p8c_corrective_sft" in lineage.unresolved_provenance
    assert "p10_pilot_manifest" in lineage.unresolved_provenance
