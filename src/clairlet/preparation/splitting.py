"""Leakage-free group-aware dataset splitting and boundary audit checks."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from pydantic import BaseModel, Field

from clairlet.schemas.canonical import CanonicalRecord, SplitName

EVAL_ONLY_DATASETS: frozenset[str] = frozenset({"LocalLLaMA/typed-extraction"})


class LeakageAuditReport(BaseModel):
    total_records: int
    doc_id_overlaps: int
    doc_hash_overlaps: int
    source_id_overlaps: int
    group_overlaps: int
    eval_only_in_non_test: int
    upstream_test_in_non_test: int
    has_leakage: bool
    details: dict[str, list[str]] = Field(default_factory=dict)


def _norm_doc_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _is_held_out_eval(rec: CanonicalRecord) -> bool:
    if rec.source_dataset in EVAL_ONLY_DATASETS:
        return True
    if rec.source_split in {"test", "test_unseen"}:
        return True
    held_out = rec.provenance.get("held_out")
    if isinstance(held_out, bool):
        return held_out
    if isinstance(held_out, str) and held_out.strip().lower() == "true":
        return True
    return False


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_splits(
    records: list[CanonicalRecord],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    cal_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, int]:
    """Deterministically assign splits grouped by transitive cluster over doc, source ID, and template family."""
    total_ratio = train_ratio + val_ratio + cal_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
    if not records:
        return {s.value: 0 for s in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.CALIBRATION, SplitName.TEST)}

    n = len(records)
    uf = _UnionFind(n)
    seen_key: dict[tuple[str, str], int] = {}

    for idx, rec in enumerate(records):
        keys = [
            ("doc_id", rec.document_id),
            ("doc_hash", _norm_doc_hash(rec.document_text)),
            ("source_rec", f"{rec.source_dataset}::{rec.source_record_id}"),
        ]
        if rec.split_group_id:
            keys.append(("group", rec.split_group_id))
        for k in keys:
            if k in seen_key:
                uf.union(idx, seen_key[k])
            else:
                seen_key[k] = idx

    clusters: dict[int, list[CanonicalRecord]] = defaultdict(list)
    for idx, rec in enumerate(records):
        clusters[uf.find(idx)].append(rec)

    def _cluster_key(cid: int) -> str:
        grp = clusters[cid]
        anchor = min(r.record_id for r in grp)
        return hashlib.sha256(f"{seed}:{anchor}".encode("utf-8")).hexdigest()

    ordered_clusters = sorted(clusters.keys(), key=_cluster_key)

    eval_clusters = [cid for cid in ordered_clusters if any(_is_held_out_eval(r) for r in clusters[cid])]
    flex_clusters = [cid for cid in ordered_clusters if not any(_is_held_out_eval(r) for r in clusters[cid])]

    counts: dict[SplitName, int] = defaultdict(int)
    for cid in eval_clusters:
        for r in clusters[cid]:
            r.split = SplitName.TEST
            counts[SplitName.TEST] += 1

    flex_total = sum(len(clusters[cid]) for cid in flex_clusters)
    test_target = int(n * test_ratio)
    cal_target = max(1, int(flex_total * (cal_ratio / max(1e-6, train_ratio + val_ratio + cal_ratio)))) if flex_total >= 4 else 0
    val_target = max(1, int(flex_total * (val_ratio / max(1e-6, train_ratio + val_ratio + cal_ratio)))) if flex_total >= 4 else 0

    for cid in flex_clusters:
        grp = clusters[cid]
        if counts[SplitName.TEST] < test_target and len(flex_clusters) >= 4:
            chosen = SplitName.TEST
        elif counts[SplitName.CALIBRATION] < cal_target:
            chosen = SplitName.CALIBRATION
        elif counts[SplitName.VALIDATION] < val_target:
            chosen = SplitName.VALIDATION
        else:
            chosen = SplitName.TRAIN
        for r in grp:
            r.split = chosen
            counts[chosen] += 1

    return {s.value: counts[s] for s in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.CALIBRATION, SplitName.TEST)}


def check_split_leakage(records: list[CanonicalRecord]) -> LeakageAuditReport:
    """Verify zero document, hash, source-ID, template-group, or eval-benchmark leakage across splits."""
    doc_ids: dict[str, set[SplitName]] = defaultdict(set)
    doc_hashes: dict[str, set[SplitName]] = defaultdict(set)
    source_ids: dict[str, set[SplitName]] = defaultdict(set)
    groups: dict[str, set[SplitName]] = defaultdict(set)
    eval_only_leaks: list[str] = []
    upstream_test_leaks: list[str] = []

    for rec in records:
        if rec.split == SplitName.UNASSIGNED:
            continue
        doc_ids[rec.document_id].add(rec.split)
        doc_hashes[_norm_doc_hash(rec.document_text)].add(rec.split)
        source_ids[f"{rec.source_dataset}::{rec.source_record_id}"].add(rec.split)
        if rec.split_group_id:
            groups[rec.split_group_id].add(rec.split)
        if rec.source_dataset in EVAL_ONLY_DATASETS and rec.split != SplitName.TEST:
            eval_only_leaks.append(rec.record_id)
        if (rec.source_split in {"test", "test_unseen"} or str(rec.provenance.get("held_out", "")).lower() == "true") and rec.split != SplitName.TEST:
            upstream_test_leaks.append(rec.record_id)

    doc_id_leaks = [k for k, v in doc_ids.items() if len(v) > 1]
    doc_hash_leaks = [k for k, v in doc_hashes.items() if len(v) > 1]
    source_id_leaks = [k for k, v in source_ids.items() if len(v) > 1]
    group_leaks = [k for k, v in groups.items() if len(v) > 1]

    has_leakage = any([doc_id_leaks, doc_hash_leaks, source_id_leaks, group_leaks, eval_only_leaks, upstream_test_leaks])
    return LeakageAuditReport(
        total_records=len(records),
        doc_id_overlaps=len(doc_id_leaks),
        doc_hash_overlaps=len(doc_hash_leaks),
        source_id_overlaps=len(source_id_leaks),
        group_overlaps=len(group_leaks),
        eval_only_in_non_test=len(eval_only_leaks),
        upstream_test_in_non_test=len(upstream_test_leaks),
        has_leakage=has_leakage,
        details={
            "doc_id_leaks": doc_id_leaks[:20],
            "doc_hash_leaks": doc_hash_leaks[:20],
            "source_id_leaks": source_id_leaks[:20],
            "group_leaks": group_leaks[:20],
            "eval_only_leaks": eval_only_leaks[:20],
            "upstream_test_leaks": upstream_test_leaks[:20],
        },
    )
