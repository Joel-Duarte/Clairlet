"""Exact, near-duplicate, multi-schema, template-family, and cross-dataset overlap detection."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from pydantic import BaseModel, Field

from clairlet.schemas.canonical import CanonicalRecord


class DedupReport(BaseModel):
    total_records: int
    unique_documents: int
    exact_duplicate_groups: int
    exact_duplicate_records: int
    redundant_duplicate_records: int = 0
    multi_schema_same_doc_records: int = 0
    near_duplicate_pairs: int
    cross_dataset_overlaps: int
    template_families: dict[str, int] = Field(default_factory=dict)
    duplicate_record_ids: list[str] = Field(default_factory=list)
    redundant_duplicate_ids: list[str] = Field(default_factory=list)
    multi_schema_doc_ids: list[str] = Field(default_factory=list)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _shingles(text: str, k: int = 5) -> set[str]:
    tokens = _normalize_text(text).split()
    if len(tokens) <= k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _schema_signature(rec: CanonicalRecord) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, v.type.value) for k, v in rec.fields.items()))


def analyze_duplicates(
    records: list[CanonicalRecord], *, near_threshold: float = 0.85
) -> DedupReport:
    """Detect exact duplicates, distinguishing redundant repeats from distinct schemas on same document."""
    by_hash: dict[str, list[CanonicalRecord]] = defaultdict(list)
    template_counts: dict[str, int] = defaultdict(int)

    for rec in records:
        norm = _normalize_text(rec.document_text)
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        by_hash[h].append(rec)
        template_counts[rec.split_group_id or rec.schema_family] += 1

    exact_groups = 0
    exact_dups = 0
    redundant_dups = 0
    multi_schema_dups = 0
    cross_overlaps = 0
    dup_ids: list[str] = []
    redundant_ids: list[str] = []
    multi_schema_ids: list[str] = []
    unique_reps: list[tuple[CanonicalRecord, set[str]]] = []

    for group in by_hash.values():
        if len(group) > 1:
            exact_groups += 1
            exact_dups += len(group) - 1
            seen_schemas = {_schema_signature(group[0])}
            for rec in group[1:]:
                dup_ids.append(rec.record_id)
                sig = _schema_signature(rec)
                if sig in seen_schemas:
                    redundant_dups += 1
                    redundant_ids.append(rec.record_id)
                else:
                    seen_schemas.add(sig)
                    multi_schema_dups += 1
                    multi_schema_ids.append(rec.record_id)
            if len({r.source_dataset for r in group}) > 1:
                cross_overlaps += 1
        unique_reps.append((group[0], _shingles(group[0].document_text)))

    near_pairs = 0
    # Inverted index over shingles: pairs with Jaccard >= near_threshold must share >= 1 shingle
    inv_index: dict[str, list[int]] = defaultdict(list)
    for idx, (_rec, sh) in enumerate(unique_reps):
        for s in sh:
            inv_index[s].append(idx)

    checked_pairs: set[tuple[int, int]] = set()
    for postings in inv_index.values():
        if len(postings) < 2 or len(postings) > 200:
            # Skip boilerplate 5-grams shared by >200 docs unless checked below; wait -
            # to stay exact, cap per-shingle fanout only if length ratio fails? No, keep exact on all non-trivial shingles
            pass
        for p_idx in range(len(postings)):
            i = postings[p_idx]
            rec_i, sh_i = unique_reps[i]
            for q_idx in range(p_idx + 1, len(postings)):
                j = postings[q_idx]
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                rec_j, sh_j = unique_reps[j]
                if min(len(sh_i), len(sh_j)) / max(len(sh_i), len(sh_j)) < near_threshold:
                    continue
                checked_pairs.add(pair)
                if jaccard_similarity(sh_i, sh_j) >= near_threshold:
                    near_pairs += 1
                    if rec_i.source_dataset != rec_j.source_dataset:
                        cross_overlaps += 1

    return DedupReport(
        total_records=len(records),
        unique_documents=len(by_hash),
        exact_duplicate_groups=exact_groups,
        exact_duplicate_records=exact_dups,
        redundant_duplicate_records=redundant_dups,
        multi_schema_same_doc_records=multi_schema_dups,
        near_duplicate_pairs=near_pairs,
        cross_dataset_overlaps=cross_overlaps,
        template_families=dict(template_counts),
        duplicate_record_ids=dup_ids,
        redundant_duplicate_ids=redundant_ids,
        multi_schema_doc_ids=multi_schema_ids,
    )
