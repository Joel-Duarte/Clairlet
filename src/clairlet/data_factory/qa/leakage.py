"""Duplicate, near-duplicate, and historical evaluation leakage screener for Phase 19 QA.

Capabilities:
1. Fail-closed sealed canonical test boundary guard (NEVER accesses the 646-record
   sealed canonical test split or `canonical.{parquet,jsonl}` / `test_*.jsonl`).
2. Exact `(record_id, field_name)` duplicate detection within and across partitions.
3. Normalized document-text SHA-256 hash duplicate detection within and across partitions.
4. Deterministic word/char shingle MinHash + LSH Jaccard near-duplicate screening.
5. Family-key overlap screening across `train`, `mining`, `adaptive_dev`,
   `calibration`, `confirmation`, and `unseen_family_eval`.
6. Historical Phase 13-18 evaluation cohort screening (`data/phase16/splits/{search,calibration,confirmation}.jsonl`,
   `data/phase18/pools/squad_confirmation.jsonl`, Phase 13 & Phase 14 eval partitions).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import iter_jsonl_streaming, stable_hash
from clairlet.data_factory.qa.verifier import extract_prompt_metadata
from clairlet.data_factory.schema import Phase19SlotRecord

FORBIDDEN_SEALED_TEST_NAMES: frozenset[str] = frozenset(
    {
        "test_sft.jsonl",
        "test_distill.jsonl",
        "test_field_level.jsonl",
        "test_head_targets.jsonl",
        "canonical.parquet",
        "canonical.jsonl",
    }
)

DEFAULT_HISTORICAL_EVAL_COHORTS: tuple[tuple[str, str], ...] = (
    ("phase16_search", "data/phase16/splits/search.jsonl"),
    ("phase16_calibration", "data/phase16/splits/calibration.jsonl"),
    ("phase16_confirmation", "data/phase16/splits/confirmation.jsonl"),
    ("phase18_squad_confirmation", "data/phase18/pools/squad_confirmation.jsonl"),
    ("phase13_search", "artifacts/phase13_cache/partitions/search.jsonl"),
    ("phase13_calibration", "artifacts/phase13_cache/partitions/calibration.jsonl"),
    ("phase13_confirmation", "artifacts/phase13_cache/partitions/confirmation.jsonl"),
    ("phase14_search", "artifacts/phase14_cache/partitions/search.jsonl"),
    ("phase14_calibration", "artifacts/phase14_cache/partitions/calibration.jsonl"),
    ("phase14_confirmation", "artifacts/phase14_cache/partitions/confirmation.jsonl"),
)

EVAL_PARTITION_ROLES: frozenset[str] = frozenset(
    {
        "adaptive_dev",
        "calibration",
        "confirmation",
        "unseen_family_eval",
        "authored_robustness",
    }
)

TRAIN_LIKE_PARTITION_ROLES: frozenset[str] = frozenset(
    {
        "train",
        "mining",
        "mining_probe",
        "mining_reserve",
    }
)

# Deterministic 64-bit affine hash constants for 64-permutation MinHash (16 bands x 4 rows)
_MASK64 = (1 << 64) - 1
_MINHASH_NUM_PERM = 64
_MINHASH_BANDS = 16
_MINHASH_ROWS = 4
_MINHASH_A: tuple[int, ...] = tuple(
    ((0x9E3779B97F4A7C15 * (i + 1)) ^ 0xBF58476D1CE4E5B9) | 1
    for i in range(_MINHASH_NUM_PERM)
)
_MINHASH_B: tuple[int, ...] = tuple(
    ((0x94D049BB133111EB * (i + 7)) ^ 0xD6E8FEB86659FD93) & _MASK64
    for i in range(_MINHASH_NUM_PERM)
)

WORD_RE = re.compile(r"\w+", re.UNICODE)


class LeakageAuditError(ValueError):
    """Raised fail-closed whenever a sealed canonical test artifact or forbidden split is touched."""


def assert_not_sealed_test_path(path: Path) -> None:
    """Refuse any read of the sealed 646-record canonical test or full canonical corpus."""
    name = path.name
    if name in FORBIDDEN_SEALED_TEST_NAMES or name.startswith("test_"):
        raise LeakageAuditError(f"Refusing to access sealed canonical test artifact: {path}")


def normalize_doc_text(text: str) -> str:
    """Canonical NFKC + casefold + collapsed-whitespace fingerprint."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def doc_text_hash(text: str) -> str:
    """SHA-256 hash of normalized document text."""
    return stable_hash(normalize_doc_text(text))


def compute_shingles(norm_text: str, *, word_k: int = 3, char_k: int = 4) -> set[int]:
    """Compute 64-bit hashed word k-shingles (falling back to char k-shingles on short text)."""
    words = WORD_RE.findall(norm_text)
    if len(words) >= word_k:
        raw_shingles = (" ".join(words[i : i + word_k]) for i in range(len(words) - word_k + 1))
    elif len(norm_text) >= char_k:
        raw_shingles = (norm_text[i : i + char_k] for i in range(len(norm_text) - char_k + 1))
    else:
        raw_shingles = (norm_text,) if norm_text else ()

    out: set[int] = set()
    for s in raw_shingles:
        digest = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
        out.add(int.from_bytes(digest, "little"))
    return out


def compute_minhash_signature(shingles: set[int]) -> tuple[int, ...]:
    """Compute a 64-element deterministic MinHash signature from 64-bit shingle hashes."""
    if not shingles:
        return (0,) * _MINHASH_NUM_PERM
    sig: list[int] = []
    for a, b in zip(_MINHASH_A, _MINHASH_B, strict=True):
        m = _MASK64
        for h in shingles:
            v = (a * h + b) & _MASK64
            if v < m:
                m = v
        sig.append(m)
    return tuple(sig)


def jaccard_similarity(a: set[int], b: set[int]) -> float:
    """Exact Jaccard similarity between two shingle sets."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def _lsh_band_keys(sig: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
    return [
        (band_idx, sig[band_idx * _MINHASH_ROWS : (band_idx + 1) * _MINHASH_ROWS])
        for band_idx in range(_MINHASH_BANDS)
    ]


def extract_document_text(row: Mapping[str, Any]) -> str:
    """Extract raw document text from a Phase 19 slot, Phase 18 slot, or CanonicalRecord dict."""
    doc = row.get("document_text")
    if isinstance(doc, str) and doc:
        return doc
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt:
        extracted, _, _ = extract_prompt_metadata(prompt)
        if extracted:
            return extracted
    return ""


def extract_family_keys(row: Mapping[str, Any]) -> set[str]:
    """Extract canonical family keys without collapsing distinct SQuAD articles into one key."""
    keys: set[str] = set()
    fk = str(row.get("family_key") or "").strip()
    if fk:
        keys.add(fk)
    sgid = str(row.get("split_group_id") or "").strip()
    if sgid:
        keys.add(sgid)
    src = str(row.get("source_dataset") or "").strip()
    sf = str(row.get("schema_family") or "").strip()

    article_title = str(row.get("article_title") or "").strip()
    if not article_title and isinstance(row.get("attribution"), dict):
        article_title = str(row["attribution"].get("article") or "").strip()
    if not article_title and isinstance(row.get("provenance"), dict):
        article_title = str(row["provenance"].get("article_title") or "").strip()
    if article_title and src == "rajpurkar/squad_v2":
        keys.add(f"squad:{article_title.replace(' ', '_')}")

    if src and sf:
        # Avoid collapsing disjoint SQuAD articles into dataset-wide `rajpurkar/squad_v2/extractive_qa`
        if not (src == "rajpurkar/squad_v2" and sf == "extractive_qa" and keys):
            if not keys:
                keys.add(f"{src}/{sf}")
    return keys


def canonical_partition_bucket(partition_role: str) -> str:
    """Normalize partition names (grouping `mining_probe`/`mining_reserve` under `mining`)."""
    p = (partition_role or "train").strip().lower()
    if p in {"mining_probe", "mining_reserve", "mining"}:
        return "mining"
    return p


@dataclass
class HistoricalEvalIndex:
    """Index of historical Phase 13-18 non-test evaluation cohorts for leakage screening."""

    cohorts_loaded: dict[str, dict[str, Any]] = field(default_factory=dict)
    record_id_to_cohorts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    doc_id_to_cohorts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    text_hash_to_cohorts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    family_key_to_cohorts: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    shingles_by_doc_hash: dict[str, set[int]] = field(default_factory=dict)
    lsh_buckets: dict[tuple[int, tuple[int, ...]], list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )
    sealed_test_accessed: bool = False

    def add_cohort_file(
        self,
        cohort_name: str,
        path: Path,
        *,
        index_minhash: bool = True,
    ) -> int:
        assert_not_sealed_test_path(path)
        if not path.is_file():
            return 0

        count = 0
        cohort_families: set[str] = set()
        cohort_hashes: set[str] = set()
        for row in iter_jsonl_streaming(path):
            if str(row.get("split", "")).lower() == "test":
                raise LeakageAuditError(f"Sealed TEST split row detected in {path}")
            count += 1
            rid = str(row.get("record_id") or "")
            did = str(row.get("document_id") or "")
            if rid:
                self.record_id_to_cohorts[rid].add(cohort_name)
            if did:
                self.doc_id_to_cohorts[did].add(cohort_name)
            for fk in extract_family_keys(row):
                self.family_key_to_cohorts[fk].add(cohort_name)
                cohort_families.add(fk)

            doc = extract_document_text(row)
            if doc:
                norm = normalize_doc_text(doc)
                th = stable_hash(norm)
                self.text_hash_to_cohorts[th].add(cohort_name)
                cohort_hashes.add(th)
                if index_minhash and th not in self.shingles_by_doc_hash:
                    sh = compute_shingles(norm)
                    self.shingles_by_doc_hash[th] = sh
                    sig = compute_minhash_signature(sh)
                    for bkey in _lsh_band_keys(sig):
                        self.lsh_buckets[bkey].append(th)

        self.cohorts_loaded[cohort_name] = {
            "path": str(path),
            "rows": count,
            "unique_doc_hashes": len(cohort_hashes),
            "unique_family_keys": len(cohort_families),
        }
        return count


def build_historical_eval_index(
    repo_root: Path,
    *,
    cohorts: Sequence[tuple[str, str]] = DEFAULT_HISTORICAL_EVAL_COHORTS,
    index_minhash: bool = True,
) -> HistoricalEvalIndex:
    """Load Phase 13-18 historical non-test eval cohorts into a `HistoricalEvalIndex`."""
    idx = HistoricalEvalIndex(sealed_test_accessed=False)
    for cohort_name, rel_path in cohorts:
        full_path = repo_root / rel_path
        assert_not_sealed_test_path(full_path)
        if full_path.is_file():
            idx.add_cohort_file(cohort_name, full_path, index_minhash=index_minhash)
    return idx


@dataclass
class LeakageReport:
    """Comprehensive duplicate, near-duplicate, cross-partition, and historical leakage report."""

    total_rows: int = 0
    unique_slots: int = 0
    unique_documents: int = 0
    exact_slot_duplicates_within: int = 0
    exact_slot_duplicates_cross: int = 0
    exact_doc_text_duplicates_within: int = 0
    exact_doc_text_duplicates_cross: int = 0
    near_duplicate_pairs_within: int = 0
    near_duplicate_pairs_cross: int = 0
    cross_partition_family_overlaps: dict[str, list[str]] = field(default_factory=dict)
    forbidden_partition_overlaps: list[str] = field(default_factory=list)
    historical_eval_overlaps: dict[str, dict[str, int]] = field(default_factory=dict)
    historical_near_duplicate_hits: dict[str, int] = field(default_factory=dict)
    sample_exact_slot_duplicates: list[dict[str, Any]] = field(default_factory=list)
    sample_near_duplicates: list[dict[str, Any]] = field(default_factory=list)
    sample_historical_hits: list[dict[str, Any]] = field(default_factory=list)
    sealed_test_accessed: bool = False

    @property
    def has_critical_leakage(self) -> bool:
        return bool(
            self.exact_slot_duplicates_cross > 0
            or self.exact_doc_text_duplicates_cross > 0
            or self.near_duplicate_pairs_cross > 0
            or self.forbidden_partition_overlaps
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sealed_test_accessed": self.sealed_test_accessed,
            "has_critical_leakage": self.has_critical_leakage,
            "total_rows": self.total_rows,
            "unique_slots": self.unique_slots,
            "unique_documents": self.unique_documents,
            "exact_slot_duplicates_within": self.exact_slot_duplicates_within,
            "exact_slot_duplicates_cross": self.exact_slot_duplicates_cross,
            "exact_doc_text_duplicates_within": self.exact_doc_text_duplicates_within,
            "exact_doc_text_duplicates_cross": self.exact_doc_text_duplicates_cross,
            "near_duplicate_pairs_within": self.near_duplicate_pairs_within,
            "near_duplicate_pairs_cross": self.near_duplicate_pairs_cross,
            "cross_partition_family_overlap_counts": {
                k: len(v) for k, v in sorted(self.cross_partition_family_overlaps.items())
            },
            "sample_cross_partition_family_overlaps": {
                k: v[:15] for k, v in sorted(self.cross_partition_family_overlaps.items()) if v
            },
            "forbidden_partition_overlaps": list(self.forbidden_partition_overlaps),
            "historical_eval_overlaps": dict(sorted(self.historical_eval_overlaps.items())),
            "historical_near_duplicate_hits": dict(sorted(self.historical_near_duplicate_hits.items())),
            "sample_exact_slot_duplicates": list(self.sample_exact_slot_duplicates),
            "sample_near_duplicates": list(self.sample_near_duplicates),
            "sample_historical_hits": list(self.sample_historical_hits),
        }


def _is_forbidden_partition_pair(p1: str, p2: str) -> bool:
    """Return True if sharing families/documents between `p1` and `p2` constitutes leakage."""
    b1 = canonical_partition_bucket(p1)
    b2 = canonical_partition_bucket(p2)
    if b1 == b2:
        return False
    # Any overlap involving eval partitions (`adaptive_dev`, `calibration`, `confirmation`,
    # `unseen_family_eval`, `authored_robustness`) with any other partition is forbidden.
    if b1 in EVAL_PARTITION_ROLES or b2 in EVAL_PARTITION_ROLES:
        return True
    return False


def screen_leakage(
    partitioned_records: Mapping[str, Iterable[Phase19SlotRecord | dict[str, Any]]],
    *,
    historical_index: HistoricalEvalIndex | None = None,
    ignore_historical_cohorts: set[str] | None = None,
    jaccard_threshold: float = 0.85,
    run_near_dup: bool = True,
    max_samples: int = 25,
) -> LeakageReport:
    """Screen one or more partitions for exact, near-duplicate, family, and historical eval leakage."""
    report = LeakageReport(sealed_test_accessed=False)
    ignored_cohorts = ignore_historical_cohorts or set()

    slot_seen: dict[tuple[str, str], str] = {}
    # text_hash -> {partition -> set[document_id]}
    doc_hash_partitions: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    # partition -> set[family_key]
    families_by_part: dict[str, set[str]] = defaultdict(set)
    # Unique document store for near-dup LSH: (partition, doc_id, text_hash) -> shingles
    doc_entries: list[tuple[str, str, str, set[int], tuple[int, ...]]] = []
    seen_doc_entry_keys: set[tuple[str, str]] = set()  # (partition, text_hash)

    hist_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"record_id": 0, "document_id": 0, "text_hash": 0, "family_key": 0}
    )
    hist_seen_record_hits: set[tuple[str, str]] = set()
    hist_seen_doc_hits: set[tuple[str, str]] = set()
    hist_seen_text_hits: set[tuple[str, str]] = set()
    hist_seen_fam_hits: set[tuple[str, str]] = set()
    hist_near_dup_counts: dict[str, int] = defaultdict(int)

    for part_name, rec_iter in partitioned_records.items():
        if part_name.strip().lower() == "test":
            raise LeakageAuditError("Forbidden partition name 'test' passed to screen_leakage")

        for raw in rec_iter:
            row = raw.to_slot_dict() if isinstance(raw, Phase19SlotRecord) else dict(raw)
            if str(row.get("split", "")).lower() == "test":
                raise LeakageAuditError(f"Sealed TEST record detected in partition {part_name!r}")

            report.total_rows += 1
            rid = str(row.get("record_id", ""))
            did = str(row.get("document_id", ""))
            fname = str(row.get("field_name", ""))
            slot_key = (rid, fname)

            if slot_key in slot_seen:
                prev_part = slot_seen[slot_key]
                if prev_part == part_name:
                    report.exact_slot_duplicates_within += 1
                else:
                    report.exact_slot_duplicates_cross += 1
                if len(report.sample_exact_slot_duplicates) < max_samples:
                    report.sample_exact_slot_duplicates.append(
                        {
                            "record_id": rid,
                            "field_name": fname,
                            "first_partition": prev_part,
                            "duplicate_partition": part_name,
                        }
                    )
            else:
                slot_seen[slot_key] = part_name

            fkeys = extract_family_keys(row)
            families_by_part[part_name].update(fkeys)

            doc_text = extract_document_text(row)
            norm_text = normalize_doc_text(doc_text) if doc_text else ""
            th = stable_hash(norm_text) if norm_text else ""
            if th:
                doc_hash_partitions[th][part_name].add(did or rid)
                if run_near_dup and (part_name, th) not in seen_doc_entry_keys:
                    seen_doc_entry_keys.add((part_name, th))
                    sh = compute_shingles(norm_text)
                    sig = compute_minhash_signature(sh)
                    doc_entries.append((part_name, did or rid, th, sh, sig))

            # Screen against historical Phase 13-18 eval cohorts
            if historical_index is not None:
                if rid and rid in historical_index.record_id_to_cohorts:
                    for cohort in historical_index.record_id_to_cohorts[rid] - ignored_cohorts:
                        if (cohort, rid) not in hist_seen_record_hits:
                            hist_seen_record_hits.add((cohort, rid))
                            hist_counts[cohort]["record_id"] += 1
                            if len(report.sample_historical_hits) < max_samples:
                                report.sample_historical_hits.append(
                                    {"cohort": cohort, "match_type": "record_id", "partition": part_name, "value": rid}
                                )
                if did and did in historical_index.doc_id_to_cohorts:
                    for cohort in historical_index.doc_id_to_cohorts[did] - ignored_cohorts:
                        if (cohort, did) not in hist_seen_doc_hits:
                            hist_seen_doc_hits.add((cohort, did))
                            hist_counts[cohort]["document_id"] += 1
                if th and th in historical_index.text_hash_to_cohorts:
                    for cohort in historical_index.text_hash_to_cohorts[th] - ignored_cohorts:
                        if (cohort, th) not in hist_seen_text_hits:
                            hist_seen_text_hits.add((cohort, th))
                            hist_counts[cohort]["text_hash"] += 1
                            if len(report.sample_historical_hits) < max_samples:
                                report.sample_historical_hits.append(
                                    {"cohort": cohort, "match_type": "text_hash", "partition": part_name, "record_id": rid}
                                )
                for fk in fkeys:
                    if fk in historical_index.family_key_to_cohorts:
                        for cohort in historical_index.family_key_to_cohorts[fk] - ignored_cohorts:
                            if (cohort, fk) not in hist_seen_fam_hits:
                                hist_seen_fam_hits.add((cohort, fk))
                                hist_counts[cohort]["family_key"] += 1
                                if len(report.sample_historical_hits) < max_samples:
                                    report.sample_historical_hits.append(
                                        {"cohort": cohort, "match_type": "family_key", "partition": part_name, "value": fk}
                                    )

    report.unique_slots = len(slot_seen)
    report.unique_documents = len(doc_hash_partitions)

    # Exact normalized doc-text duplicates within (distinct doc_ids) & across partitions
    for th, part_map in doc_hash_partitions.items():
        if len(part_map) > 1:
            report.exact_doc_text_duplicates_cross += 1
            part_names = sorted(part_map.keys())
            for i in range(len(part_names)):
                for j in range(i + 1, len(part_names)):
                    if _is_forbidden_partition_pair(part_names[i], part_names[j]):
                        msg = f"doc_text_overlap:{part_names[i]}__{part_names[j]}"
                        if msg not in report.forbidden_partition_overlaps:
                            report.forbidden_partition_overlaps.append(msg)
        for doc_ids in part_map.values():
            if len(doc_ids) > 1:
                report.exact_doc_text_duplicates_within += len(doc_ids) - 1

    # Pairwise family-key overlaps across partitions
    part_list = sorted(families_by_part.keys())
    for i in range(len(part_list)):
        for j in range(i + 1, len(part_list)):
            p1, p2 = part_list[i], part_list[j]
            overlap = sorted(families_by_part[p1] & families_by_part[p2])
            pair_key = f"{p1}__{p2}"
            report.cross_partition_family_overlaps[pair_key] = overlap
            if overlap and _is_forbidden_partition_pair(p1, p2):
                report.forbidden_partition_overlaps.append(
                    f"family_overlap:{pair_key}:{len(overlap)}"
                )

    # LSH MinHash near-duplicate screening within/across partitions and against historical eval index
    if run_near_dup and doc_entries:
        buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
        checked_pairs: set[tuple[int, int]] = set()
        for idx, (part_name, did, th, sh, sig) in enumerate(doc_entries):
            candidates: set[int] = set()
            for bkey in _lsh_band_keys(sig):
                for prev_idx in buckets[bkey]:
                    candidates.add(prev_idx)
                buckets[bkey].append(idx)

            for prev_idx in candidates:
                pair = (prev_idx, idx)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                p_prev, did_prev, th_prev, sh_prev, _ = doc_entries[prev_idx]
                if th_prev == th:
                    continue  # Exact text duplicates already counted above
                sim = jaccard_similarity(sh_prev, sh)
                if sim >= jaccard_threshold:
                    if p_prev == part_name:
                        report.near_duplicate_pairs_within += 1
                    else:
                        report.near_duplicate_pairs_cross += 1
                        if _is_forbidden_partition_pair(p_prev, part_name):
                            msg = f"near_dup_overlap:{min(p_prev, part_name)}__{max(p_prev, part_name)}"
                            if msg not in report.forbidden_partition_overlaps:
                                report.forbidden_partition_overlaps.append(msg)
                    if len(report.sample_near_duplicates) < max_samples:
                        report.sample_near_duplicates.append(
                            {
                                "partition_a": p_prev,
                                "doc_id_a": did_prev,
                                "partition_b": part_name,
                                "doc_id_b": did,
                                "jaccard": round(sim, 4),
                            }
                        )

            # Screen against historical eval LSH index (excluding exact text hash hits)
            if historical_index is not None and historical_index.lsh_buckets:
                hist_cand_hashes: set[str] = set()
                for bkey in _lsh_band_keys(sig):
                    for h_th in historical_index.lsh_buckets.get(bkey, ()):
                        if h_th != th:
                            hist_cand_hashes.add(h_th)
                matched_cohorts_for_doc: set[str] = set()
                for h_th in hist_cand_hashes:
                    h_sh = historical_index.shingles_by_doc_hash.get(h_th)
                    if not h_sh:
                        continue
                    sim = jaccard_similarity(sh, h_sh)
                    if sim >= jaccard_threshold:
                        for cohort in historical_index.text_hash_to_cohorts.get(h_th, set()) - ignored_cohorts:
                            if cohort not in matched_cohorts_for_doc:
                                matched_cohorts_for_doc.add(cohort)
                                hist_near_dup_counts[cohort] += 1
                                if len(report.sample_historical_hits) < max_samples:
                                    report.sample_historical_hits.append(
                                        {
                                            "cohort": cohort,
                                            "match_type": "near_duplicate_text",
                                            "partition": part_name,
                                            "doc_id": did,
                                            "jaccard": round(sim, 4),
                                        }
                                    )

    report.historical_eval_overlaps = {
        k: v for k, v in hist_counts.items() if any(v.values())
    }
    report.historical_near_duplicate_hits = dict(hist_near_dup_counts)
    return report
