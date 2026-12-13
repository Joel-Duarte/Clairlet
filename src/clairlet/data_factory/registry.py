"""Unified streaming dataset registry backed by SQLite + byte-offset JSONL access.

Supports 100k–1M+ extraction slots without loading datasets into RAM simultaneously,
preserves all Phase 19 source/provenance/skill/observability/family metadata, and
provides persistent tokenization caching keyed by `(prompt_sha256, completion_sha256)`.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import sha256_file, stable_hash

REGISTRY_SCHEMA_VERSION = "phase19-registry-v1"

_DDL = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_key TEXT PRIMARY KEY,
    source_dataset TEXT NOT NULL,
    source_revision TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    total_supervised_tokens INTEGER NOT NULL,
    reservoir_category TEXT NOT NULL,
    admission_tier TEXT NOT NULL,
    partition_role TEXT NOT NULL,
    registered_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS slots (
    slot_uid INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_key TEXT NOT NULL,
    record_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    source_revision TEXT NOT NULL,
    field_name TEXT NOT NULL,
    field_type TEXT NOT NULL,
    field_instructions TEXT NOT NULL,
    expected_status TEXT NOT NULL,
    observability_state TEXT NOT NULL,
    expected_value_json TEXT NOT NULL,
    has_evidence INTEGER NOT NULL,
    list_item_count INTEGER,
    language TEXT NOT NULL,
    document_genre TEXT NOT NULL,
    semantic_skill TEXT NOT NULL,
    schema_family TEXT NOT NULL,
    source_family TEXT NOT NULL,
    family_key TEXT NOT NULL,
    generator_family TEXT,
    renderer_family TEXT,
    verification_method TEXT NOT NULL,
    annotation_provenance TEXT NOT NULL,
    admission_tier TEXT NOT NULL,
    source_license TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    training_compatible INTEGER NOT NULL,
    partition_role TEXT NOT NULL,
    reservoir_category TEXT NOT NULL,
    counterfactual_group TEXT,
    supervised_tokens INTEGER,
    prompt_tokens INTEGER,
    file_path TEXT NOT NULL,
    byte_offset INTEGER NOT NULL,
    UNIQUE(dataset_key, record_id, field_name)
);

CREATE INDEX IF NOT EXISTS idx_slots_partition_compat ON slots(partition_role, training_compatible);
CREATE INDEX IF NOT EXISTS idx_slots_type_obs ON slots(field_type, observability_state);
CREATE INDEX IF NOT EXISTS idx_slots_reservoir ON slots(reservoir_category, admission_tier);
CREATE INDEX IF NOT EXISTS idx_slots_skill ON slots(semantic_skill);
CREATE INDEX IF NOT EXISTS idx_slots_lang ON slots(language);
CREATE INDEX IF NOT EXISTS idx_slots_family ON slots(family_key);

CREATE TABLE IF NOT EXISTS token_cache (
    cache_key TEXT PRIMARY KEY,
    prompt_tokens INTEGER NOT NULL,
    supervised_tokens INTEGER NOT NULL,
    bpe_verified INTEGER NOT NULL,
    grammar_verified INTEGER
);
"""


def _list_len_or_none(field_type: str, expected_value: Any) -> int | None:
    if field_type == "list" and isinstance(expected_value, list):
        return len(expected_value)
    return None


class UnifiedDatasetRegistry:
    """SQLite-backed streaming registry for Clairlet Phase 19 canonical slot datasets."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        if read_only:
            uri = self.db_path.resolve().as_uri() + "?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path))
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.executescript(_DDL)
            self.conn.commit()
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> UnifiedDatasetRegistry:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def lookup_token_cache(self, prompt: str, completion: str) -> dict[str, Any] | None:
        """Retrieve cached tokenization stats for `(prompt, completion)` if present."""
        key = stable_hash(prompt + "\x1f" + completion)
        row = self.conn.execute(
            "SELECT prompt_tokens, supervised_tokens, bpe_verified, grammar_verified "
            "FROM token_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "prompt_tokens": int(row["prompt_tokens"]),
            "supervised_tokens": int(row["supervised_tokens"]),
            "bpe_verified": bool(row["bpe_verified"]),
            "grammar_verified": (
                None if row["grammar_verified"] is None else bool(row["grammar_verified"])
            ),
        }

    def store_token_cache(
        self,
        prompt: str,
        completion: str,
        *,
        prompt_tokens: int,
        supervised_tokens: int,
        bpe_verified: bool,
        grammar_verified: bool | None,
    ) -> None:
        """Persist tokenization/grammar verification result into the local token cache."""
        key = stable_hash(prompt + "\x1f" + completion)
        self.conn.execute(
            "INSERT OR REPLACE INTO token_cache "
            "(cache_key, prompt_tokens, supervised_tokens, bpe_verified, grammar_verified) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                key,
                int(prompt_tokens),
                int(supervised_tokens),
                1 if bpe_verified else 0,
                None if grammar_verified is None else (1 if grammar_verified else 0),
            ),
        )

    def register_jsonl(
        self,
        dataset_key: str,
        jsonl_path: Path,
        *,
        default_reservoir_category: str = "B_forge_v2_synthetic",
        default_admission_tier: str = "quarantined",
        default_partition_role: str = "train",
        batch_size: int = 2000,
    ) -> dict[str, Any]:
        """Stream-index a canonical Phase 19 JSONL file into the registry with byte offsets."""
        path = Path(jsonl_path).resolve()
        file_hash = sha256_file(path)

        # Idempotent replace for this dataset_key
        self.conn.execute("DELETE FROM slots WHERE dataset_key = ?", (dataset_key,))
        self.conn.execute("DELETE FROM datasets WHERE dataset_key = ?", (dataset_key,))

        row_count = 0
        total_sup_tokens = 0
        first_source = dataset_key
        first_rev = "unknown"
        batch: list[tuple[Any, ...]] = []

        sql = """
        INSERT OR REPLACE INTO slots (
            dataset_key, record_id, document_id, source_record_id, source_dataset,
            source_revision, field_name, field_type, field_instructions, expected_status,
            observability_state, expected_value_json, has_evidence, list_item_count,
            language, document_genre, semantic_skill, schema_family, source_family,
            family_key, generator_family, renderer_family, verification_method,
            annotation_provenance, admission_tier, source_license, difficulty,
            training_compatible, partition_role, reservoir_category, counterfactual_group,
            supervised_tokens, prompt_tokens, file_path, byte_offset
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?
        )
        """

        with path.open("rb") as fh:
            while True:
                offset = fh.tell()
                raw_line = fh.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped.decode("utf-8"))
                if row_count == 0:
                    first_source = str(row.get("source_dataset", dataset_key))
                    first_rev = str(row.get("source_revision", "unknown"))

                field_type = str(row["field_type"])
                expected_status = str(row.get("expected_status", "present"))
                expected_value = row.get("expected_value")
                obs = str(
                    row.get("observability_state")
                    or (
                        "false"
                        if field_type == "boolean"
                        and expected_status == "present"
                        and expected_value is False
                        else (
                            "zero"
                            if field_type in {"number", "duration"}
                            and expected_status == "present"
                            and (expected_value == 0 or expected_value == "PT0S")
                            else expected_status
                        )
                    )
                )
                sup_toks = (
                    int(row["supervised_tokens"])
                    if row.get("supervised_tokens") is not None
                    else None
                )
                prompt_toks = (
                    int(row["prompt_tokens"]) if row.get("prompt_tokens") is not None else None
                )
                if sup_toks is not None:
                    total_sup_tokens += sup_toks

                batch.append(
                    (
                        dataset_key,
                        str(row["record_id"]),
                        str(row.get("document_id", row["record_id"])),
                        str(row.get("source_record_id", row["record_id"])),
                        str(row.get("source_dataset", dataset_key)),
                        str(row.get("source_revision", "unknown")),
                        str(row["field_name"]),
                        field_type,
                        str(row.get("field_instructions", "")),
                        expected_status,
                        obs,
                        json.dumps(expected_value, ensure_ascii=False),
                        1 if row.get("evidence_spans") else 0,
                        _list_len_or_none(field_type, expected_value),
                        str(row.get("language", "en")),
                        str(row.get("document_genre", "general")),
                        str(row.get("semantic_skill", "general_extraction")),
                        str(row.get("schema_family", "general")),
                        str(row.get("source_family") or row.get("family_key") or dataset_key),
                        str(row.get("family_key") or row.get("source_family") or dataset_key),
                        row.get("generator_family"),
                        row.get("renderer_family"),
                        str(row.get("verification_method", "pending")),
                        str(row.get("annotation_provenance", "unverified")),
                        str(row.get("admission_tier", default_admission_tier)),
                        str(row.get("source_license", "unknown")),
                        str(row.get("difficulty", "medium")),
                        1 if row.get("training_compatible", True) else 0,
                        str(row.get("partition_role", default_partition_role)),
                        str(row.get("reservoir_category", default_reservoir_category)),
                        row.get("counterfactual_group"),
                        sup_toks,
                        prompt_toks,
                        str(path),
                        int(offset),
                    )
                )
                row_count += 1
                if len(batch) >= batch_size:
                    self.conn.executemany(sql, batch)
                    batch.clear()

        if batch:
            self.conn.executemany(sql, batch)
            batch.clear()

        self.conn.execute(
            "INSERT INTO datasets (dataset_key, source_dataset, source_revision, file_path, "
            "file_sha256, row_count, total_supervised_tokens, reservoir_category, "
            "admission_tier, partition_role) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                dataset_key,
                first_source,
                first_rev,
                str(path),
                file_hash,
                row_count,
                total_sup_tokens,
                default_reservoir_category,
                default_admission_tier,
                default_partition_role,
            ),
        )
        self.conn.commit()
        return {
            "dataset_key": dataset_key,
            "file_path": str(path),
            "file_sha256": file_hash,
            "row_count": row_count,
            "total_supervised_tokens": total_sup_tokens,
        }

    def fetch_slot_by_uid(self, slot_uid: int) -> dict[str, Any]:
        """O(1) byte-offset fetch of one full JSON slot record from disk."""
        row = self.conn.execute(
            "SELECT file_path, byte_offset FROM slots WHERE slot_uid = ?",
            (slot_uid,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown slot_uid: {slot_uid}")
        with Path(row["file_path"]).open("rb") as fh:
            fh.seek(int(row["byte_offset"]))
            return json.loads(fh.readline().decode("utf-8"))

    def fetch_slots_by_uids(self, slot_uids: list[int]) -> list[dict[str, Any]]:
        """Batch-fetch full JSON slot records grouped by file path to minimize open/seek overhead."""
        if not slot_uids:
            return []
        placeholders = ",".join("?" for _ in slot_uids)
        rows = self.conn.execute(
            f"SELECT slot_uid, file_path, byte_offset FROM slots WHERE slot_uid IN ({placeholders})",
            slot_uids,
        ).fetchall()
        by_file: dict[str, list[tuple[int, int]]] = {}
        for r in rows:
            by_file.setdefault(str(r["file_path"]), []).append(
                (int(r["byte_offset"]), int(r["slot_uid"]))
            )
        loaded: dict[int, dict[str, Any]] = {}
        for fpath, pairs in by_file.items():
            pairs.sort()
            with Path(fpath).open("rb") as fh:
                for offset, uid in pairs:
                    fh.seek(offset)
                    loaded[uid] = json.loads(fh.readline().decode("utf-8"))
        return [loaded[uid] for uid in slot_uids if uid in loaded]

    def iter_metadata(
        self,
        *,
        partition_role: str | None = None,
        training_compatible_only: bool = False,
        reservoir_category: str | None = None,
        admission_tiers: tuple[str, ...] | None = None,
        field_type: str | None = None,
        semantic_skill: str | None = None,
        language: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream lightweight metadata rows (without document/prompt text) matching filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if partition_role is not None:
            clauses.append("partition_role = ?")
            params.append(partition_role)
        if training_compatible_only:
            clauses.append("training_compatible = 1")
            clauses.append("supervised_tokens IS NOT NULL")
            clauses.append("supervised_tokens > 0")
        if reservoir_category is not None:
            clauses.append("reservoir_category = ?")
            params.append(reservoir_category)
        if admission_tiers:
            placeholders = ",".join("?" for _ in admission_tiers)
            clauses.append(f"admission_tier IN ({placeholders})")
            params.extend(admission_tiers)
        if field_type is not None:
            clauses.append("field_type = ?")
            params.append(field_type)
        if semantic_skill is not None:
            clauses.append("semantic_skill = ?")
            params.append(semantic_skill)
        if language is not None:
            clauses.append("language = ?")
            params.append(language)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        query = (
            "SELECT slot_uid, dataset_key, record_id, document_id, source_dataset, field_name, "
            "field_type, expected_status, observability_state, list_item_count, language, "
            "document_genre, semantic_skill, schema_family, source_family, family_key, "
            "generator_family, renderer_family, annotation_provenance, admission_tier, "
            "difficulty, training_compatible, partition_role, reservoir_category, "
            "counterfactual_group, supervised_tokens, prompt_tokens "
            f"FROM slots{where} ORDER BY slot_uid"
        )
        cur = self.conn.execute(query, params)
        while True:
            chunk = cur.fetchmany(2000)
            if not chunk:
                break
            for row in chunk:
                yield dict(row)

    def summarize(
        self,
        *,
        partition_role: str | None = None,
        training_compatible_only: bool = False,
    ) -> dict[str, Any]:
        """Compute exact SQL-aggregated coverage, token capacity, and effective family diversity."""
        clauses: list[str] = []
        params: list[Any] = []
        if partition_role is not None:
            clauses.append("partition_role = ?")
            params.append(partition_role)
        if training_compatible_only:
            clauses.append("training_compatible = 1")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

        def _group_counts(col: str) -> dict[str, dict[str, int]]:
            rows = self.conn.execute(
                f"SELECT COALESCE({col}, 'none') AS k, COUNT(*) AS n, "
                f"COALESCE(SUM(supervised_tokens), 0) AS toks "
                f"FROM slots{where} GROUP BY k ORDER BY n DESC",
                params,
            ).fetchall()
            return {str(r["k"]): {"slots": int(r["n"]), "tokens": int(r["toks"])} for r in rows}

        totals = self.conn.execute(
            f"SELECT COUNT(*) AS n, COUNT(DISTINCT document_id) AS docs, "
            f"COUNT(DISTINCT family_key) AS fams, "
            f"COALESCE(SUM(supervised_tokens), 0) AS sup_toks, "
            f"COALESCE(SUM(prompt_tokens), 0) AS prompt_toks, "
            f"SUM(CASE WHEN has_evidence = 1 THEN 1 ELSE 0 END) AS with_ev "
            f"FROM slots{where}",
            params,
        ).fetchone()

        # Effective family diversity exp(H)
        fam_rows = self.conn.execute(
            f"SELECT family_key, COUNT(*) AS n FROM slots{where} GROUP BY family_key",
            params,
        ).fetchall()
        total_n = int(totals["n"]) if totals else 0
        entropy = 0.0
        if total_n > 0:
            for r in fam_rows:
                p = int(r["n"]) / total_n
                if p > 0:
                    entropy -= p * math.log(p)
        eff_families = round(math.exp(entropy), 2) if total_n > 0 else 0.0

        return {
            "registry_schema_version": REGISTRY_SCHEMA_VERSION,
            "total_slots": total_n,
            "unique_documents": int(totals["docs"]) if totals else 0,
            "unique_families": int(totals["fams"]) if totals else 0,
            "effective_family_diversity": eff_families,
            "total_supervised_tokens": int(totals["sup_toks"]) if totals else 0,
            "total_prompt_tokens": int(totals["prompt_toks"]) if totals else 0,
            "evidence_coverage_rate": round(int(totals["with_ev"]) / total_n, 4) if total_n else 0.0,
            "by_reservoir_category": _group_counts("reservoir_category"),
            "by_admission_tier": _group_counts("admission_tier"),
            "by_field_type": _group_counts("field_type"),
            "by_observability_state": _group_counts("observability_state"),
            "by_language": _group_counts("language"),
            "by_semantic_skill": _group_counts("semantic_skill"),
            "by_document_genre": _group_counts("document_genre"),
            "by_source_dataset": _group_counts("source_dataset"),
        }
