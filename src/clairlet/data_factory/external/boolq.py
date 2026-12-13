"""Priority 2 converter: BoolQ (`google/boolq`) grounded boolean extraction.

Key guarantees:
- Pinned commit SHA `35b264d03638db9f4ce671b711558bf7ff0f80d5` (`CC-BY-SA-3.0` + Wikipedia).
- Official TRAIN split ONLY (`data/train-00000-of-00001.parquet`).
- Screens out pairs lacking lexical/semantic anchoring in the passage.
- Screens against historical Wikipedia eval families (`HistoricalEvalScreen`).
- Balances `true`, `false`, and strictly verified zero-overlap `missing` (NEVER maps unknown to false).
- Attaches exact sentence-level `EvidenceSpanRecord` verified against `document_text`.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from clairlet.data_factory.external.common import (
    ExternalSourceResult,
    HistoricalEvalScreen,
    SourceConversionStats,
    build_slot_dict,
    content_tokens,
    make_doc_id,
    make_stable_id,
    normalize_title_key,
)
from clairlet.data_factory.schema import EvidenceSpanRecord

BOOLQ_DATASET = "google/boolq"
BOOLQ_REVISION = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
BOOLQ_LICENSE = "CC-BY-SA-3.0 (BoolQ annotations); Wikipedia source passages retain CC-BY-SA-3.0/GFDL terms"
BOOLQ_TRAIN_FILE = "data/train-00000-of-00001.parquet"

_SENTENCE_SPLIT_RE = re.compile(r"[^.!?\n]+(?:[.!?]+(?:\s|$)|\n|$)")
_TOPIC_LEAD_RE = re.compile(
    r"^(?:The\s+|A\s+|An\s+)?([A-Z][A-Za-z0-9'’\-]+(?:\s+[A-Z0-9][A-Za-z0-9'’\-]+){0,4})"
)


def fetch_boolq_train_rows(cache_path: Path) -> list[dict[str, Any]]:
    """Download/cache BoolQ official train parquet (3.7 MB) and return rows."""
    import pyarrow.parquet as pq

    if not cache_path.is_file():
        from huggingface_hub import hf_hub_download

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=BOOLQ_DATASET,
                repo_type="dataset",
                revision=BOOLQ_REVISION,
                filename=BOOLQ_TRAIN_FILE,
            )
        )
        cache_path.write_bytes(downloaded.read_bytes())

    return pq.read_table(cache_path).to_pylist()


def infer_passage_topic(passage: str) -> str:
    """Infer Wikipedia lead topic phrase from the opening clause of a BoolQ passage."""
    head = passage.strip().split("(", 1)[0].split(" is ", 1)[0].split(" was ", 1)[0].split(" are ", 1)[0]
    m = _TOPIC_LEAD_RE.match(head.strip())
    if m is not None:
        return m.group(1).strip()
    words = passage.strip().split()[:4]
    return " ".join(words)


def _best_supporting_sentence(passage: str, q_tokens: set[str]) -> tuple[EvidenceSpanRecord | None, int]:
    """Locate the highest-overlap sentence span in `passage` for `q_tokens`."""
    best_span: EvidenceSpanRecord | None = None
    best_hits = 0
    for m in _SENTENCE_SPLIT_RE.finditer(passage):
        sent = m.group(0).strip()
        if not sent:
            continue
        s_start = passage.find(sent, m.start())
        if s_start == -1:
            continue
        hits = len(q_tokens & content_tokens(sent, min_len=3))
        if hits > best_hits:
            best_hits = hits
            best_span = EvidenceSpanRecord(start=s_start, end=s_start + len(sent), text=passage[s_start : s_start + len(sent)])
    return best_span, best_hits


def _format_boolq_question(question: str) -> str:
    q = " ".join(str(question).strip().split())
    if not q:
        return q
    q = q[0].upper() + q[1:]
    if not q.endswith("?"):
        q += "?"
    return q


def convert_boolq_records(
    raw_rows: Iterable[dict[str, Any]],
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_per_polarity: int = 1200,
    missing_ratio: float = 0.18,
    seed: int = 1902,
) -> ExternalSourceResult:
    """Convert BoolQ official train rows into balanced, passage-grounded boolean slots."""
    stats = SourceConversionStats(
        source_key="boolq",
        source_dataset=BOOLQ_DATASET,
        source_revision=BOOLQ_REVISION,
        source_split="train",
        source_license=BOOLQ_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="CC-BY-SA-3.0 share-alike attribution applies; Wikipedia passages screened against Phase 16/18 eval families.",
    )
    result = ExternalSourceResult(stats=stats)

    true_candidates: list[dict[str, Any]] = []
    false_candidates: list[dict[str, Any]] = []
    all_passages_pool: list[tuple[str, str, set[str]]] = []

    for idx, row in enumerate(raw_rows):
        stats.downloaded += 1
        passage = str(row.get("passage", "")).strip()
        question_raw = str(row.get("question", "")).strip()
        ans = row.get("answer")

        if not isinstance(ans, bool):
            stats.note_reject("non_boolean_answer")
            continue
        if len(passage) < 60 or len(passage) > 6500:
            stats.note_reject("passage_length_out_of_bounds")
            continue
        if not question_raw or len(question_raw) < 8:
            stats.note_reject("empty_or_short_question")
            continue

        topic = infer_passage_topic(passage)
        if eval_screen is not None:
            overlap = eval_screen.overlap_reason(document_text=passage, title=topic, check_title=True)
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        q_toks = content_tokens(question_raw, min_len=3)
        p_toks = content_tokens(passage, min_len=3)
        if not q_toks:
            stats.note_reject("no_question_content_tokens")
            continue
        overlap_toks = q_toks & p_toks
        recall = len(overlap_toks) / len(q_toks)

        # Strict lexical anchor gate: require strong direct passage anchoring to filter external-knowledge pairs
        min_hits = 2 if len(q_toks) >= 2 else 1
        if len(overlap_toks) < min_hits or recall < 0.45:
            stats.note_reject("weak_passage_lexical_anchor")
            continue

        ev_span, sent_hits = _best_supporting_sentence(passage, q_toks)
        if ev_span is None or sent_hits < 1:
            stats.note_reject("no_supporting_sentence_span")
            continue

        q_clean = _format_boolq_question(question_raw)
        topic_key = normalize_title_key(topic) or hashlib.sha256(passage[:120].encode("utf-8")).hexdigest()[:12]
        fam_key = f"boolq:{topic_key.replace(' ', '_')[:48]}"
        doc_id = make_doc_id(BOOLQ_DATASET, "en", f"train_{idx}", passage)
        src_rid = f"boolq_train_{idx}"
        rec_id = make_stable_id(BOOLQ_DATASET, BOOLQ_REVISION, src_rid)

        instr = (
            f"Based ONLY on the supplied passage, determine whether the following question is answered "
            f"affirmatively (true), negatively (false), or not determinable from the passage (null): {q_clean}"
        )
        slot, errs = build_slot_dict(
            record_id=rec_id,
            document_id=doc_id,
            source_record_id=src_rid,
            source_dataset=BOOLQ_DATASET,
            source_revision=BOOLQ_REVISION,
            source_split="train",
            source_license=BOOLQ_LICENSE,
            commercial_allowed=True,
            redistribution_allowed=True,
            document_text=passage,
            field_name="is_supported",
            field_type="boolean",
            field_instructions=instr,
            field_spec={
                "name": "is_supported",
                "type": "boolean",
                "nullable": True,
                "instructions": instr,
            },
            expected_status="present",
            expected_value=ans,
            evidence_spans=[ev_span],
            language="en",
            document_genre="encyclopedic_article_excerpt",
            semantic_skill="boolean_entailment",
            semantic_skills=["boolean_entailment"] if ans else ["boolean_entailment", "boolean_negation"],
            schema_family="boolq_boolean_entailment",
            family_key=fam_key,
            annotation_provenance="upstream_human_annotation",
            admission_tier="qualified_upstream_human",
            verification_method="boolq_lexical_anchor_and_sentence_span_replay",
            verification_tier="silver",
            reservoir_category="C_natural_upstream_human",
            pool_origin="external:boolq",
            difficulty="medium" if ans else "hard",
            provenance={
                "upstream_question": question_raw,
                "inferred_topic": topic,
                "question_token_recall": round(recall, 3),
                "sentence_anchor_hits": sent_hits,
            },
        )
        stats.candidate += 1
        if errs or slot is None:
            stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            continue

        if ans:
            true_candidates.append(slot)
        else:
            false_candidates.append(slot)
        all_passages_pool.append((passage, fam_key, p_toks))

    rng = random.Random(seed)
    rng.shuffle(true_candidates)
    rng.shuffle(false_candidates)

    balanced_cap = min(max_per_polarity, len(true_candidates), len(false_candidates))
    if balanced_cap == 0:
        # Fallback for small test fixtures that only supply one polarity
        selected_tf = true_candidates[:max_per_polarity] + false_candidates[:max_per_polarity]
    else:
        selected_tf = true_candidates[:balanced_cap] + false_candidates[:balanced_cap]

    # Record trimmed excess cleanly (not rejected for quality, just not selected)
    result.admitted.extend(selected_tf)
    stats.admitted += len(selected_tf)

    # Verified zero-overlap missingness pairs (NEVER map unknown to false!)
    target_missing = int(round(len(selected_tf) * missing_ratio))
    if target_missing > 0 and len(all_passages_pool) >= 4:
        rng.shuffle(all_passages_pool)
        missing_emitted = 0
        pool_n = len(all_passages_pool)
        for q_idx, src_slot in enumerate(selected_tf):
            if missing_emitted >= target_missing:
                break
            q_raw = str(src_slot["provenance"]["upstream_question"])
            q_toks = content_tokens(q_raw, min_len=3)
            if len(q_toks) < 2:
                continue
            # Scan deterministic offset window for a passage with ZERO content-token overlap
            chosen_passage: tuple[str, str] | None = None
            for step in range(1, min(40, pool_n)):
                cand_pass, cand_fam, cand_toks = all_passages_pool[(q_idx * 7 + step) % pool_n]
                if cand_fam == src_slot["family_key"]:
                    continue
                if not (q_toks & cand_toks):
                    chosen_passage = (cand_pass, cand_fam)
                    break
            if chosen_passage is None:
                continue

            miss_passage, miss_fam = chosen_passage
            q_clean = _format_boolq_question(q_raw)
            instr = (
                f"Based ONLY on the supplied passage, determine whether the following question is answered "
                f"affirmatively (true), negatively (false), or not determinable from the passage (null): {q_clean}"
            )
            src_rid = f"{src_slot['source_record_id']}:zero_overlap_missing"
            rec_id = make_stable_id(BOOLQ_DATASET, BOOLQ_REVISION, src_rid)
            doc_id = make_doc_id(BOOLQ_DATASET, "en", src_rid, miss_passage)

            miss_slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=src_rid,
                source_dataset=BOOLQ_DATASET,
                source_revision=BOOLQ_REVISION,
                source_split="train",
                source_license=BOOLQ_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=miss_passage,
                field_name="is_supported",
                field_type="boolean",
                field_instructions=instr,
                field_spec={
                    "name": "is_supported",
                    "type": "boolean",
                    "nullable": True,
                    "instructions": instr,
                },
                expected_status="missing",
                expected_value=None,
                evidence_spans=[],
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="distractor_missingness",
                semantic_skills=["distractor_missingness", "boolean_entailment"],
                schema_family="boolq_boolean_entailment",
                family_key=miss_fam,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="boolq_zero_overlap_cross_passage_missingness",
                verification_tier="silver",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:boolq",
                difficulty="hard",
                provenance={
                    "upstream_question": q_raw,
                    "question_source_record_id": src_slot["source_record_id"],
                    "verified_zero_content_overlap": True,
                },
            )
            stats.candidate += 1
            if errs or miss_slot is None:
                stats.note_reject(f"missing_semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                continue
            result.admitted.append(miss_slot)
            stats.admitted += 1
            missing_emitted += 1

    return result
