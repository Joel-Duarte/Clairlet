"""Atomic JSONL and Parquet persistence for CanonicalRecord collections."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from clairlet.schemas.canonical import CanonicalRecord, SplitName

DEV_SPLITS: tuple[str, ...] = (
    SplitName.TRAIN.value,
    SplitName.VALIDATION.value,
    SplitName.CALIBRATION.value,
)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_jsonl_atomic(path: Path, records: Iterable[CanonicalRecord]) -> int:
    """Atomically write records to a JSONL file."""
    lines: list[str] = []
    for rec in records:
        lines.append(rec.model_dump_json())
    payload = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(path, payload)
    return len(lines)


def append_jsonl_atomic(path: Path, record: CanonicalRecord) -> None:
    """Append one record safely (creates parent directory if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[CanonicalRecord]:
    """Read CanonicalRecord items from JSONL."""
    if not path.exists():
        return []
    records: list[CanonicalRecord] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                records.append(CanonicalRecord.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Malformed CanonicalRecord at {path}:{line_no}: {exc}") from exc
    return records


def write_parquet_atomic(path: Path, records: list[CanonicalRecord]) -> int:
    """Atomically write CanonicalRecord items to Parquet with lossless JSON payload column + indexed metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {
        "record_id": [r.record_id for r in records],
        "document_id": [r.document_id for r in records],
        "source_dataset": [r.source_dataset for r in records],
        "source_revision": [r.source_revision for r in records],
        "source_license": [r.source_license for r in records],
        "language": [r.language for r in records],
        "document_category": [r.document_category for r in records],
        "schema_family": [r.schema_family for r in records],
        "difficulty": [r.difficulty.value for r in records],
        "verification_tier": [r.verification_tier.value for r in records],
        "split": [r.split.value for r in records],
        "commercial_allowed": [r.commercial_allowed for r in records],
        "redistribution_allowed": [r.redistribution_allowed for r in records],
        "quarantined": [r.quarantined for r in records],
        "canonical_json": [json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in records],
    }
    table = pa.table(rows)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".parquet.tmp", dir=str(path.parent))
    os.close(fd)
    try:
        pq.write_table(table, tmp_name, compression="zstd")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return len(records)


def read_parquet(path: Path) -> list[CanonicalRecord]:
    """Read CanonicalRecord items losslessly from Parquet."""
    if not path.exists():
        return []
    table = pq.read_table(path)
    col = table.column("canonical_json").to_pylist()
    return [CanonicalRecord.model_validate_json(raw) for raw in col]


def read_parquet_splits(
    path: Path,
    allowed_splits: Sequence[str | SplitName] = DEV_SPLITS,
) -> list[CanonicalRecord]:
    """Read only requested splits from Parquet using storage-level pushdown filtering before JSON parsing."""
    if not path.exists():
        return []
    norm_splits = [s.value if isinstance(s, SplitName) else str(s) for s in allowed_splits]
    if not norm_splits:
        return []
    table = pq.read_table(
        path,
        columns=["canonical_json"],
        filters=[("split", "in", norm_splits)],
    )
    col = table.column("canonical_json").to_pylist()
    return [CanonicalRecord.model_validate_json(raw) for raw in col]


def read_dev_records(
    path: Path,
    splits: Sequence[str | SplitName] = DEV_SPLITS,
) -> list[CanonicalRecord]:
    """Safely load development splits ONLY; blocks any test-split request or unguarded JSONL parsing."""
    norm_splits = tuple(s.value if isinstance(s, SplitName) else str(s) for s in splits)
    if SplitName.TEST.value in norm_splits:
        raise PermissionError("Sealed 'test' split cannot be loaded through read_dev_records().")
    invalid = [s for s in norm_splits if s not in DEV_SPLITS]
    if invalid:
        raise ValueError(f"Unsupported non-dev split(s) requested: {invalid}")
    if path.suffix != ".parquet":
        raise PermissionError(
            f"Refusing eager non-Parquet read of {path}; use a Parquet store with pushdown split filtering."
        )
    records = read_parquet_splits(path, allowed_splits=norm_splits)
    if any(r.split == SplitName.TEST for r in records):
        raise PermissionError("Sealed test payload detected after Parquet filter; aborting.")
    return records


def materialize_dev_parquet(src_parquet: Path, dst_dev_parquet: Path) -> dict[str, Any]:
    """Materialize a physically separated dev Parquet containing train/validation/calibration only."""
    table = pq.read_table(src_parquet, filters=[("split", "in", list(DEV_SPLITS))])
    split_vals = table.column("split").to_pylist()
    if SplitName.TEST.value in split_vals:
        raise PermissionError("Refusing to write dev Parquet containing test rows.")

    dst_dev_parquet.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_dev_parquet.name}.", suffix=".parquet.tmp", dir=str(dst_dev_parquet.parent))
    os.close(fd)
    try:
        pq.write_table(table, tmp_name, compression="zstd")
        os.replace(tmp_name, dst_dev_parquet)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return {
        "source": str(src_parquet),
        "destination": str(dst_dev_parquet),
        "total_rows": table.num_rows,
        "by_split": dict(sorted(Counter(split_vals).items())),
    }
