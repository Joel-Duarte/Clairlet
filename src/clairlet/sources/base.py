"""Base adapter contract and ingestion reporting."""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Iterable

from pydantic import BaseModel, Field

from clairlet.schemas.canonical import CanonicalRecord, FieldType
from clairlet.sources.registry import SourceDatasetSpec

logger = logging.getLogger("clairlet.sources")


class IngestionResult(BaseModel):
    source_dataset: str
    records: list[CanonicalRecord] = Field(default_factory=list)
    total_seen: int = 0
    accepted: int = 0
    rejected: int = 0
    rejected_reasons: dict[str, int] = Field(default_factory=dict)
    error: str | None = None


def stable_doc_id(source_dataset: str, text: str) -> str:
    digest = hashlib.sha256(f"{source_dataset}\n{text}".encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


def map_field_type(raw_type: str | None) -> FieldType:
    if not raw_type:
        return FieldType.TEXT
    norm = raw_type.strip().lower()
    mapping = {
        "text": FieldType.TEXT,
        "string": FieldType.TEXT,
        "str": FieldType.TEXT,
        "number": FieldType.NUMBER,
        "float": FieldType.NUMBER,
        "integer": FieldType.NUMBER,
        "int": FieldType.NUMBER,
        "date": FieldType.DATE,
        "time": FieldType.TIME,
        "datetime": FieldType.DATETIME,
        "duration": FieldType.DURATION,
        "boolean": FieldType.BOOLEAN,
        "bool": FieldType.BOOLEAN,
        "enum": FieldType.ENUM,
        "object": FieldType.OBJECT,
        "list": FieldType.LIST,
        "array": FieldType.LIST,
        "compute": FieldType.COMPUTE,
        "estimate": FieldType.ESTIMATE,
        "forecast": FieldType.FORECAST,
    }
    return mapping.get(norm, FieldType.TEXT)


class BaseSourceAdapter(ABC):
    spec: SourceDatasetSpec

    def __init__(self, spec: SourceDatasetSpec) -> None:
        self.spec = spec

    @abstractmethod
    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        """Convert one raw dataset row to CanonicalRecord or return (None, rejection_reason)."""

    def ingest_rows(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        limit: int | None = None,
        split: str = "train",
        config_name: str | None = None,
    ) -> IngestionResult:
        accepted_records: list[CanonicalRecord] = []
        reasons: Counter[str] = Counter()
        total_seen = 0
        for row in rows:
            if limit is not None and len(accepted_records) >= limit:
                break
            total_seen += 1
            try:
                rec, reason = self.convert_row(row, split=split, config_name=config_name)
            except Exception as exc:  # defensive rejection
                reasons[f"exception:{type(exc).__name__}"] += 1
                continue
            if rec is None:
                reasons[reason or "unknown_rejection"] += 1
                continue
            accepted_records.append(rec)
        return IngestionResult(
            source_dataset=self.spec.repo_id,
            records=accepted_records,
            total_seen=total_seen,
            accepted=len(accepted_records),
            rejected=sum(reasons.values()),
            rejected_reasons=dict(reasons),
        )

    def ingest_from_hf(
        self,
        *,
        limit: int = 100,
        split: str = "train",
        config_name: str | None = None,
    ) -> IngestionResult:
        """Stream rows from Hugging Face Hub without downloading full dataset archives."""
        import gc
        import os

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from datasets import load_dataset

        cfg = config_name or self.spec.default_config
        try:
            ds = load_dataset(
                self.spec.repo_id,
                name=None if cfg == "default" else cfg,
                split=split,
                streaming=True,
                revision=self.spec.revision,
            )
            # Take slightly more than limit to accommodate rejected rows
            bounded = list(ds.take(max(limit * 2, limit + 50)))
            del ds
            gc.collect()
            return self.ingest_rows(bounded, limit=limit, split=split, config_name=cfg)
        except Exception as exc:
            logger.warning("Failed streaming %s (%s/%s): %s", self.spec.repo_id, cfg, split, exc)
            return IngestionResult(
                source_dataset=self.spec.repo_id,
                error=f"{type(exc).__name__}: {exc}",
            )
