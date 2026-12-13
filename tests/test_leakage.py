"""Tests proving zero dataset leakage, eval-only isolation, and split-aware exports."""

from pathlib import Path

from clairlet.generators import generate_batch
from clairlet.preparation import (
    analyze_duplicates,
    assign_splits,
    check_split_leakage,
    export_all_splits,
)
from clairlet.schemas import CanonicalRecord, FieldLabel, FieldSpec, FieldType, SplitName
from clairlet.schemas.storage import (
    materialize_dev_parquet,
    read_dev_records,
    write_parquet_atomic,
)


def test_eval_only_benchmarks_and_upstream_test_splits_never_leak() -> None:
    records = generate_batch(count=30, seed=42)
    # Add LocalLLaMA/typed-extraction marked as upstream train -> MUST still go to TEST
    eval_rec = CanonicalRecord(
        record_id="localllama::1",
        document_id="doc_ll_1",
        source_dataset="LocalLLaMA/typed-extraction",
        source_record_id="sq1",
        source_revision="00fc13e7b8d1",
        source_split="train",
        source_license="CC-BY-SA-4.0",
        document_text="Sanskrit began in an oral tradition.",
        fields={"tradition": FieldSpec(name="tradition", type=FieldType.TEXT)},
        original_labels={"tradition": FieldLabel(value="oral tradition")},
        split_group_id="localllama::squad2",
    )
    # Add an upstream test_unseen record
    unseen_rec = CanonicalRecord(
        record_id="liquidai::u1",
        document_id="doc_liq_u1",
        source_dataset="LiquidAI/structured-extraction",
        source_record_id="u1",
        source_revision="8e75ddc465f0",
        source_split="test_unseen",
        source_license="Apache-2.0",
        document_text="Appointment with Dr. Silva on 2026-06-01.",
        fields={"doctor": FieldSpec(name="doctor", type=FieldType.TEXT)},
        original_labels={"doctor": FieldLabel(value="Dr. Silva")},
        split_group_id="liquidai::medical",
    )
    # Add a multi-schema record sharing the exact same document as records[0]
    alt_schema = records[0].model_copy(deep=True)
    alt_schema.record_id = "alt_schema_0"
    alt_schema.split_group_id = "different_group_tag"
    alt_schema.fields = {"only_one": FieldSpec(name="only_one", type=FieldType.TEXT)}
    alt_schema.original_labels = {"only_one": FieldLabel(value="ok")}
    alt_schema.verified_labels = {}

    # Add a genuinely redundant duplicate
    dup_rec = records[1].model_copy(deep=True)
    dup_rec.record_id = "dup_1"

    all_recs = records + [eval_rec, unseen_rec, alt_schema, dup_rec]
    assign_splits(all_recs, seed=42)

    leakage = check_split_leakage(all_recs)
    assert not leakage.has_leakage, leakage.model_dump()
    assert eval_rec.split == SplitName.TEST
    assert unseen_rec.split == SplitName.TEST
    assert alt_schema.split == records[0].split
    assert dup_rec.split == records[1].split

    dedup = analyze_duplicates(all_recs)
    assert dedup.multi_schema_same_doc_records >= 1
    assert dedup.redundant_duplicate_records >= 1


def test_split_aware_exports_only_contain_own_split(tmp_path: Path) -> None:
    records = generate_batch(count=40, seed=7)
    assign_splits(records, seed=7)

    sft_summary = export_all_splits(records, tmp_path, "sft")
    fld_summary = export_all_splits(records, tmp_path, "field-level")

    for sp in ("train", "validation", "calibration", "test"):
        p_sft = Path(sft_summary[sp][0])
        p_fld = Path(fld_summary[sp][0])
        assert p_sft.exists() and p_fld.exists()
        import json

        sft_rows = [json.loads(line) for line in p_sft.read_text().splitlines() if line.strip()]
        fld_rows = [json.loads(line) for line in p_fld.read_text().splitlines() if line.strip()]
        assert all(r["split"] == sp for r in sft_rows)
        assert all(r["split"] == sp for r in fld_rows)


def test_storage_level_test_isolation_blocks_unparsed_test_payloads(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytest

    records = generate_batch(count=12, seed=99)
    assign_splits(records, seed=99)
    parquet_path = tmp_path / "mixed.parquet"
    write_parquet_atomic(parquet_path, records)

    # Inject a corrupted unparseable JSON payload strictly in a sealed test row
    tbl = pq.read_table(parquet_path)
    col_dict = tbl.to_pydict()
    for i, sp in enumerate(col_dict["split"]):
        if sp == "test":
            col_dict["canonical_json"][i] = "<<<SEALED_TEST_SENTINEL_UNPARSEABLE>>>"
    if "test" not in col_dict["split"]:
        # Guarantee at least one poisoned test row exists
        for k in col_dict:
            col_dict[k].append(col_dict[k][0])
        col_dict["record_id"][-1] = "poisoned::test::0"
        col_dict["split"][-1] = "test"
        col_dict["canonical_json"][-1] = "<<<SEALED_TEST_SENTINEL_UNPARSEABLE>>>"

    poisoned_pq = tmp_path / "poisoned.parquet"
    pq.write_table(pa.table(col_dict), poisoned_pq)

    # 1. read_dev_records MUST succeed cleanly because Parquet pushdown skips 'test' BEFORE deserializing JSON
    dev_recs = read_dev_records(poisoned_pq)
    assert dev_recs
    assert all(r.split != SplitName.TEST for r in dev_recs)

    # 2. Requesting test or passing raw JSONL must raise PermissionError
    with pytest.raises(PermissionError):
        read_dev_records(poisoned_pq, splits=("test",))
    with pytest.raises(PermissionError):
        read_dev_records(poisoned_pq, splits=("train", "test"))
    with pytest.raises(PermissionError):
        read_dev_records(tmp_path / "canonical.jsonl")

    # 3. Physically materialized dev Parquet contains zero test rows
    dev_pq = tmp_path / "dev_canonical.parquet"
    summary = materialize_dev_parquet(poisoned_pq, dev_pq)
    assert "test" not in summary["by_split"]
    assert all(sp in {"train", "validation", "calibration"} for sp in pq.read_table(dev_pq, columns=["split"]).column("split").to_pylist())

    # 4. If workspace dev_canonical.parquet is present, verify zero test rows on disk (without touching canonical.jsonl test split)
    ws_dev = Path("data/v5/dev_canonical.parquet")
    if ws_dev.exists():
        ws_splits = set(pq.read_table(ws_dev, columns=["split"]).column("split").to_pylist())
        assert ws_splits <= {"train", "validation", "calibration"}
        assert "test" not in ws_splits
