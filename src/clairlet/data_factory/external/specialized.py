"""Priority 5 specialized external dataset converters and preserved quarantines.

Includes:
- `allenai/qasper` (CC-BY-4.0): grounded Boolean (`yes_no`), explicit human `unanswerable`
  missingness, multi-span lists, and scientific extractive QA.
- `nc33/MultiSpanQA` (MIT / Wikipedia CC-BY-SA-3.0): genuine multi-span list extraction (`list`).
- `hugosousa/TimeQA` (BSD-3-Clause-Clear / Wikipedia): temporal relation extraction & temporal missingness.
- `rajpurkar/squad_v2` (local train JSON, CC-BY-SA-4.0): eval-screened answerable + adversarial missingness.
- `google-research-datasets/tydiqa` (local train parquet, CC-BY-4.0): 9-language multilingual extraction
  with deterministic UTF-8 offset repair (keeping HTML & ambiguous/unverified rows strictly quarantined).
- Preserved quarantines: `kiddothe2b/contract-nli` (CC-BY-NC-SA-4.0 non-commercial + NDA rights) and
  `The-Atticus-Project/cuad` (unresolved commercial contract source rights).
"""

from __future__ import annotations

import json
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
    find_date_evidence_span,
    find_evidence_span,
    has_html_markup,
    make_doc_id,
    make_stable_id,
    normalize_title_key,
    parse_surface_date_to_iso,
)
from clairlet.data_factory.schema import EvidenceSpanRecord
from clairlet.preparation.phase16_datasets import (
    CUAD_REVISION,
    SQUAD_REVISION,
    TYDI_LANGUAGES,
    TYDI_REVISION,
)

QASPER_DATASET = "allenai/qasper"
QASPER_REVISION = "fdc9d8214fbab5dd782958601db4d678e6934a54"
QASPER_LICENSE = "CC-BY-4.0 (AllenAI QASPER over arXiv/ACL scientific papers)"

MULTISPANQA_DATASET = "nc33/MultiSpanQA"
MULTISPANQA_REVISION = "f6cb7963ca2f6db2529f0b8c7241595a87dd361e"
MULTISPANQA_LICENSE = "MIT (MultiSpanQA annotations); Wikipedia/Natural Questions passages retain CC-BY-SA-3.0 terms"

TIMEQA_DATASET = "hugosousa/TimeQA"
TIMEQA_REVISION = "1db7060e4ba5934c25025f107cbf3017e13ef1f6"
TIMEQA_LICENSE = "BSD-3-Clause-Clear (TimeQA); Wikipedia passages retain CC-BY-SA-3.0 terms"

CONTRACTNLI_DATASET = "kiddothe2b/contract-nli"
CONTRACTNLI_REVISION = "059927b91122a6827e7dbb4f296f6da8f5dcee1c"
CONTRACTNLI_LICENSE = "CC-BY-NC-SA-4.0 (NON-COMMERCIAL; commercial NDA source rights unresolved)"

SQUAD_DATASET = "rajpurkar/squad_v2"
SQUAD_LICENSE = "CC-BY-SA-4.0 (SQuAD v2.0); Wikipedia passages retain CC-BY-SA-3.0/GFDL terms"

TYDI_DATASET = "google-research-datasets/tydiqa"
TYDI_LICENSE = "CC-BY-4.0 (Google Research TyDi QA); Wikipedia passages retain CC-BY-SA-3.0/GFDL terms"

_NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?", "%", ")", "]", "}", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m"}
_NO_SPACE_AFTER = {"(", "[", "{", "$", "#"}


# ---------------------------------------------------------------------------
# 1. QASPER (`allenai/qasper`)
# ---------------------------------------------------------------------------

def fetch_qasper_train_rows(cache_path: Path) -> list[dict[str, Any]]:
    """Fetch/cache QASPER official train parquet (888 NLP papers) from HF parquet branch."""
    import pyarrow.parquet as pq

    if not cache_path.is_file():
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        remote = f"datasets/{QASPER_DATASET}@refs/convert/parquet/qasper/train/0000.parquet"
        with fs.open(remote, "rb") as in_fh:
            cache_path.write_bytes(in_fh.read())

    return pq.read_table(cache_path).to_pylist()


def _build_qasper_excerpt(
    title: str,
    abstract: str,
    full_text: dict[str, Any],
    evidence_texts: list[str],
    *,
    max_chars: int = 4800,
) -> str:
    """Build a natural paper excerpt (Title + Abstract + matching section(s)) within Flash token budget."""
    parts: list[str] = []
    if title:
        parts.append(f"Title: {title.strip()}")
    if abstract:
        parts.append(f"Abstract: {abstract.strip()}")

    sec_names = list(full_text.get("section_name") or [])
    sec_paras = list(full_text.get("paragraphs") or [])
    norm_ev = [e.strip().lower() for e in evidence_texts if isinstance(e, str) and len(e.strip()) >= 15]

    matched_sections: list[str] = []
    fallback_sections: list[str] = []
    for sname, plist in zip(sec_names, sec_paras):
        paras = [str(p).strip() for p in (plist or []) if str(p).strip()]
        if not paras:
            continue
        sec_block = f"{sname}\n" + "\n".join(paras) if sname else "\n".join(paras)
        sec_low = sec_block.lower()
        if norm_ev and any(ev[:60] in sec_low for ev in norm_ev):
            matched_sections.append(sec_block)
        else:
            fallback_sections.append(sec_block)

    cur = "\n\n".join(parts)
    for block in matched_sections + fallback_sections:
        if len(cur) + len(block) + 2 <= max_chars:
            cur = f"{cur}\n\n{block}" if cur else block
        elif block in matched_sections:
            # If the matched section itself is very long, include only paragraphs around the evidence
            lines = block.splitlines()
            ev_lines = [ln for ln in lines if any(ev[:45] in ln.lower() for ev in norm_ev)]
            compact = "\n".join(ev_lines[:6])
            if compact and len(cur) + len(compact) + 2 <= max_chars:
                cur = f"{cur}\n\n{compact}" if cur else compact
    return cur.strip()


def convert_qasper_records(
    raw_papers: Iterable[dict[str, Any]],
    *,
    max_boolean: int = 600,
    max_missing: int = 500,
    max_list: int = 500,
    max_text: int = 350,
    seed: int = 1906,
) -> ExternalSourceResult:
    """Convert QASPER official train papers into grounded boolean, unanswerable, list, and text slots."""
    stats = SourceConversionStats(
        source_key="qasper",
        source_dataset=QASPER_DATASET,
        source_revision=QASPER_REVISION,
        source_split="train",
        source_license=QASPER_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="CC-BY-4.0 expert-annotated NLP research papers (ACL/arXiv); official train split only.",
    )
    result = ExternalSourceResult(stats=stats)
    buckets: dict[str, list[dict[str, Any]]] = {"boolean": [], "missing": [], "list": [], "text": []}

    for paper in raw_papers:
        stats.downloaded += 1
        paper_id = str(paper.get("id", "")).strip()
        title = str(paper.get("title", "")).strip()
        abstract = str(paper.get("abstract", "")).strip()
        full_text = paper.get("full_text") or {}
        qas = paper.get("qas") or {}
        questions = list(qas.get("question") or [])
        q_ids = list(qas.get("question_id") or [])
        answers_list = list(qas.get("answers") or [])

        fam_key = f"qasper:{paper_id}"

        for q_idx, (question, qid, ans_wrap) in enumerate(zip(questions, q_ids, answers_list)):
            q_str = str(question or "").strip()
            if not q_str:
                continue
            ann_list = list((ans_wrap or {}).get("answer") or [])
            if not ann_list:
                continue

            stats.candidate += 1
            src_rid = f"qasper:{paper_id}:{qid or q_idx}"
            rec_id = make_stable_id(QASPER_DATASET, QASPER_REVISION, src_rid)

            # Check unanimous unanswerable
            unans_flags = [bool(a.get("unanswerable")) for a in ann_list]
            if all(unans_flags):
                doc_text = _build_qasper_excerpt(title, abstract, full_text, [])
                if len(doc_text) < 80:
                    stats.note_reject("qasper_short_excerpt")
                    continue
                doc_id = make_doc_id(QASPER_DATASET, "en", f"{paper_id}:unans:{q_idx}", doc_text)
                instr = f"{q_str} Return the answer from the paper excerpt, or null if not stated."
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_rid,
                    source_dataset=QASPER_DATASET,
                    source_revision=QASPER_REVISION,
                    source_split="train",
                    source_license=QASPER_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=doc_text,
                    field_name="answer",
                    field_type="text",
                    field_instructions=instr,
                    field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": instr},
                    expected_status="missing",
                    expected_value=None,
                    evidence_spans=[],
                    language="en",
                    document_genre="scientific_paper",
                    semantic_skill="distractor_missingness",
                    schema_family="qasper_unanswerable",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="qualified_upstream_human",
                    verification_method="qasper_unanimous_expert_unanswerable",
                    verification_tier="gold",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:qasper",
                    difficulty="hard",
                    provenance={"paper_id": paper_id, "num_annotators": len(ann_list)},
                )
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    buckets["missing"].append(slot)
                continue

            # Check unanimous yes/no boolean
            yn_vals = [a.get("yes_no") for a in ann_list if not a.get("unanswerable")]
            if yn_vals and all(isinstance(v, bool) for v in yn_vals) and len(set(yn_vals)) == 1:
                bool_val = bool(yn_vals[0])
                ev_texts: list[str] = []
                for a in ann_list:
                    ev_texts.extend(str(e).strip() for e in (a.get("highlighted_evidence") or a.get("evidence") or []) if str(e).strip())
                doc_text = _build_qasper_excerpt(title, abstract, full_text, ev_texts)
                ev_spans: list[EvidenceSpanRecord] = []
                for et in ev_texts[:3]:
                    sp = find_evidence_span(doc_text, et, case_insensitive=True)
                    if sp is not None:
                        ev_spans.append(sp)
                if not ev_spans:
                    stats.note_reject("qasper_boolean_evidence_not_in_excerpt")
                    continue
                doc_id = make_doc_id(QASPER_DATASET, "en", f"{paper_id}:bool:{q_idx}", doc_text)
                instr = (
                    f"Based ONLY on the supplied paper excerpt, answer whether the following question is "
                    f"affirmed (true), negated (false), or undetermined (null): {q_str}"
                )
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_rid,
                    source_dataset=QASPER_DATASET,
                    source_revision=QASPER_REVISION,
                    source_split="train",
                    source_license=QASPER_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=doc_text,
                    field_name="is_affirmed",
                    field_type="boolean",
                    field_instructions=instr,
                    field_spec={"name": "is_affirmed", "type": "boolean", "nullable": True, "instructions": instr},
                    expected_status="present",
                    expected_value=bool_val,
                    evidence_spans=ev_spans,
                    language="en",
                    document_genre="scientific_paper",
                    semantic_skill="boolean_entailment",
                    semantic_skills=["boolean_entailment"] if bool_val else ["boolean_entailment", "boolean_negation"],
                    schema_family="qasper_boolean",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="qualified_upstream_human",
                    verification_method="qasper_expert_yes_no_and_evidence_span_replay",
                    verification_tier="gold",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:qasper",
                    difficulty="medium" if bool_val else "hard",
                    provenance={"paper_id": paper_id, "num_annotators": len(ann_list)},
                )
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    buckets["boolean"].append(slot)
                continue

            # Check extractive spans (multi-span list or single-span text)
            chosen_ann = next(
                (a for a in ann_list if not a.get("unanswerable") and (a.get("extractive_spans") or [])),
                None,
            )
            if chosen_ann is None:
                stats.note_reject("qasper_freeform_only_excluded")
                continue
            ext_spans = [str(s).strip() for s in (chosen_ann.get("extractive_spans") or []) if str(s).strip()]
            ev_texts = [str(e).strip() for e in (chosen_ann.get("highlighted_evidence") or chosen_ann.get("evidence") or []) if str(e).strip()]
            doc_text = _build_qasper_excerpt(title, abstract, full_text, ev_texts + ext_spans)

            found_spans: list[tuple[int, str, EvidenceSpanRecord]] = []
            ok = True
            for sp_txt in ext_spans:
                if len(sp_txt) > 120:
                    ok = False
                    break
                sp = find_evidence_span(doc_text, sp_txt, case_insensitive=True)
                if sp is None:
                    ok = False
                    break
                found_spans.append((sp.start, sp.text, sp))

            if not ok or not found_spans:
                stats.note_reject("qasper_extractive_span_not_in_excerpt")
                continue

            doc_id = make_doc_id(QASPER_DATASET, "en", f"{paper_id}:ext:{q_idx}", doc_text)
            if len(found_spans) >= 2 and len(found_spans) <= 8:
                found_spans.sort(key=lambda t: t[0])
                vals = [t[1] for t in found_spans]
                evs = [t[2] for t in found_spans]
                instr = f"{q_str} Return all exact matching answer spans in source order."
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_rid,
                    source_dataset=QASPER_DATASET,
                    source_revision=QASPER_REVISION,
                    source_split="train",
                    source_license=QASPER_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=doc_text,
                    field_name="answer_spans",
                    field_type="list",
                    field_instructions=instr,
                    field_spec={
                        "name": "answer_spans",
                        "type": "list",
                        "items": "text",
                        "ordered": True,
                        "nullable": True,
                        "instructions": instr,
                    },
                    expected_status="present",
                    expected_value=vals,
                    evidence_spans=evs,
                    language="en",
                    document_genre="scientific_paper",
                    semantic_skill="multi_span_list",
                    schema_family="qasper_multi_span",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="qualified_upstream_human",
                    verification_method="qasper_extractive_multi_span_replay",
                    verification_tier="gold",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:qasper",
                    difficulty="hard",
                    provenance={"paper_id": paper_id},
                )
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    buckets["list"].append(slot)
            elif len(found_spans) == 1:
                _, txt, ev = found_spans[0]
                instr = f"{q_str} Copy the exact answer span from the paper excerpt."
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_rid,
                    source_dataset=QASPER_DATASET,
                    source_revision=QASPER_REVISION,
                    source_split="train",
                    source_license=QASPER_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=doc_text,
                    field_name="answer",
                    field_type="text",
                    field_instructions=instr,
                    field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": instr},
                    expected_status="present",
                    expected_value=txt,
                    evidence_spans=[ev],
                    language="en",
                    document_genre="scientific_paper",
                    semantic_skill="extractive_qa",
                    schema_family="qasper_extractive",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="qualified_upstream_human",
                    verification_method="qasper_extractive_span_replay",
                    verification_tier="gold",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:qasper",
                    difficulty="medium",
                    provenance={"paper_id": paper_id},
                )
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    buckets["text"].append(slot)

    rng = random.Random(seed)
    caps = {"boolean": max_boolean, "missing": max_missing, "list": max_list, "text": max_text}
    for k, items in buckets.items():
        rng.shuffle(items)
        chosen = items[: caps[k]]
        result.admitted.extend(chosen)
        stats.admitted += len(chosen)
    return result


# ---------------------------------------------------------------------------
# 2. MultiSpanQA (`nc33/MultiSpanQA`)
# ---------------------------------------------------------------------------

def fetch_multispanqa_train_rows(cache_path: Path) -> list[dict[str, Any]]:
    """Download/cache `nc33/MultiSpanQA` official train JSON."""
    if not cache_path.is_file():
        from huggingface_hub import hf_hub_download

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=MULTISPANQA_DATASET,
                repo_type="dataset",
                revision=MULTISPANQA_REVISION,
                filename="train (2).json",
            )
        )
        cache_path.write_bytes(downloaded.read_bytes())

    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "data" in raw:
        return list(raw["data"])
    if isinstance(raw, list):
        return raw
    return []


def detokenize_bio_tokens(tokens: list[str], labels: list[str]) -> tuple[str, list[EvidenceSpanRecord]]:
    """Detokenize Penn-Treebank tokens while tracking exact character spans for BIO-tagged answers."""
    chunks: list[str] = []
    token_bounds: list[tuple[int, int]] = []
    cur_len = 0
    prev_tok = ""
    in_open_quote = False

    for tok_raw in tokens:
        tok = '"' if tok_raw in {"``", "''"} else str(tok_raw)
        need_space = cur_len > 0
        if tok in _NO_SPACE_BEFORE:
            need_space = False
        elif prev_tok in _NO_SPACE_AFTER:
            need_space = False
        elif tok == '"' and in_open_quote:
            need_space = False
        elif prev_tok == '"' and in_open_quote:
            need_space = False

        if need_space:
            chunks.append(" ")
            cur_len += 1
        start = cur_len
        chunks.append(tok)
        cur_len += len(tok)
        token_bounds.append((start, cur_len))
        if tok == '"':
            in_open_quote = not in_open_quote
        prev_tok = tok

    doc_text = "".join(chunks)
    spans: list[EvidenceSpanRecord] = []
    cur_start: int | None = None
    cur_end: int | None = None
    for (ts, te), tag in zip(token_bounds, labels):
        if tag == "B":
            if cur_start is not None and cur_end is not None:
                spans.append(EvidenceSpanRecord(start=cur_start, end=cur_end, text=doc_text[cur_start:cur_end]))
            cur_start, cur_end = ts, te
        elif tag == "I" and cur_start is not None:
            cur_end = te
        else:
            if cur_start is not None and cur_end is not None:
                spans.append(EvidenceSpanRecord(start=cur_start, end=cur_end, text=doc_text[cur_start:cur_end]))
                cur_start, cur_end = None, None
    if cur_start is not None and cur_end is not None:
        spans.append(EvidenceSpanRecord(start=cur_start, end=cur_end, text=doc_text[cur_start:cur_end]))

    return doc_text, spans


def convert_multispanqa_records(
    raw_rows: Iterable[dict[str, Any]],
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_slots: int = 1200,
    seed: int = 1907,
) -> ExternalSourceResult:
    """Convert MultiSpanQA official train rows into genuine multi-span list slots."""
    stats = SourceConversionStats(
        source_key="multispanqa",
        source_dataset=MULTISPANQA_DATASET,
        source_revision=MULTISPANQA_REVISION,
        source_split="train",
        source_license=MULTISPANQA_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="MIT annotation repository over Natural Questions / Wikipedia passages; screened against eval families.",
    )
    result = ExternalSourceResult(stats=stats)
    candidates: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        stats.downloaded += 1
        ctx_tokens = row.get("context") or []
        labels = row.get("label") or []
        q_tokens = row.get("question") or []
        if not isinstance(ctx_tokens, list) or not isinstance(labels, list) or len(ctx_tokens) != len(labels):
            stats.note_reject("malformed_tokens_or_labels")
            continue

        doc_text, spans = detokenize_bio_tokens([str(t) for t in ctx_tokens], [str(lb) for lb in labels])
        if len(doc_text) < 50 or len(doc_text) > 6500:
            stats.note_reject("passage_length_out_of_bounds")
            continue

        if len(spans) < 2 or len(spans) > 10:
            stats.note_reject("not_multi_span_2_to_10")
            continue

        if eval_screen is not None:
            overlap = eval_screen.overlap_reason(document_text=doc_text, check_title=False)
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        q_text = " ".join(str(t) for t in q_tokens).strip() if isinstance(q_tokens, list) else str(q_tokens).strip()
        if not q_text:
            stats.note_reject("empty_question")
            continue
        q_clean = q_text[0].upper() + q_text[1:]
        if not q_clean.endswith("?"):
            q_clean += "?"

        src_rid = str(row.get("id") or f"msqa_{idx}")
        rec_id = make_stable_id(MULTISPANQA_DATASET, MULTISPANQA_REVISION, src_rid)
        doc_id = make_doc_id(MULTISPANQA_DATASET, "en", src_rid, doc_text)
        fam_key = f"multispanqa:{make_stable_id(doc_text[:180])[:12]}"
        instr = f"{q_clean} Return every exact matching answer span from the passage as a list in source order."

        stats.candidate += 1
        slot, errs = build_slot_dict(
            record_id=rec_id,
            document_id=doc_id,
            source_record_id=src_rid,
            source_dataset=MULTISPANQA_DATASET,
            source_revision=MULTISPANQA_REVISION,
            source_split="train",
            source_license=MULTISPANQA_LICENSE,
            commercial_allowed=True,
            redistribution_allowed=True,
            document_text=doc_text,
            field_name="answer_items",
            field_type="list",
            field_instructions=instr,
            field_spec={
                "name": "answer_items",
                "type": "list",
                "items": "text",
                "ordered": True,
                "nullable": True,
                "instructions": instr,
            },
            expected_status="present",
            expected_value=[sp.text for sp in spans],
            evidence_spans=spans,
            language="en",
            document_genre="encyclopedic_article_excerpt",
            semantic_skill="multi_span_list",
            semantic_skills=["multi_span_list", "ordered_unordered_list"],
            schema_family="multispanqa_list",
            family_key=fam_key,
            annotation_provenance="upstream_human_annotation",
            admission_tier="qualified_upstream_human",
            verification_method="multispanqa_bio_detokenization_exact_offset_replay",
            verification_tier="gold",
            reservoir_category="C_natural_upstream_human",
            pool_origin="external:multispanqa",
            difficulty="medium" if len(spans) <= 3 else "hard",
            provenance={"question_type": row.get("type"), "structure": row.get("structure")},
        )
        if errs or slot is None:
            stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            continue
        candidates.append(slot)

    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = candidates[:max_slots]
    result.admitted.extend(chosen)
    stats.admitted += len(chosen)
    return result


# ---------------------------------------------------------------------------
# 3. TimeQA (`hugosousa/TimeQA`)
# ---------------------------------------------------------------------------

def fetch_timeqa_bounded_sample(
    cache_path: Path,
    *,
    max_raw_rows: int = 2500,
) -> list[dict[str, Any]]:
    """Stream a bounded number of JSON objects from `hugosousa/TimeQA/train.json` without downloading 300 MB."""
    if cache_path.is_file():
        rows: list[dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                    if len(rows) >= max_raw_rows:
                        break
        return rows

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    remote = f"datasets/{TIMEQA_DATASET}@{TIMEQA_REVISION}/train.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    dec = json.JSONDecoder()
    rows = []
    buf = ""
    started = False

    with fs.open(remote, "r", encoding="utf-8", errors="replace") as in_fh, cache_path.open("w", encoding="utf-8") as out_fh:
        while len(rows) < max_raw_rows:
            chunk = in_fh.read(262_144)
            if not chunk:
                break
            buf += chunk
            pos = 0
            if not started:
                bracket = buf.find("[")
                if bracket == -1:
                    continue
                pos = bracket + 1
                started = True
            while len(rows) < max_raw_rows:
                while pos < len(buf) and buf[pos] in " \r\n\t,":
                    pos += 1
                if pos >= len(buf) or buf[pos] == "]":
                    break
                try:
                    obj, end = dec.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict):
                    out_fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    rows.append(obj)
                pos = end
            buf = buf[pos:]
    return rows


def _window_timeqa_context(context: str, anchor_terms: list[str], *, max_chars: int = 4400) -> str:
    """Return a clean bounded window of `context` preserving temporal context around anchors."""
    if len(context) <= max_chars:
        return context
    hit_positions: list[int] = []
    ctx_low = context.lower()
    for term in anchor_terms:
        t = term.strip().lower()
        if len(t) >= 3:
            p = ctx_low.find(t)
            if p != -1:
                hit_positions.append(p)
    if not hit_positions:
        return context[:max_chars].rsplit(" ", 1)[0].strip()

    center = hit_positions[0]
    start = max(0, center - max_chars // 2)
    end = min(len(context), start + max_chars)
    start = max(0, end - max_chars)
    window = context[start:end]
    if start > 0:
        first_sp = window.find(" ")
        if first_sp != -1 and first_sp < 60:
            window = window[first_sp + 1 :]
    if end < len(context):
        last_sp = window.rfind(" ")
        if last_sp > len(window) - 60:
            window = window[:last_sp]
    return window.strip()


def convert_timeqa_records(
    raw_rows: Iterable[dict[str, Any]],
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_present: int = 750,
    max_missing: int = 350,
    seed: int = 1908,
) -> ExternalSourceResult:
    """Convert TimeQA official train rows into temporal relation and temporal missingness slots."""
    stats = SourceConversionStats(
        source_key="timeqa",
        source_dataset=TIMEQA_DATASET,
        source_revision=TIMEQA_REVISION,
        source_split="train",
        source_license=TIMEQA_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="BSD-3-Clause-Clear TimeQA over Wikipedia biographies; screened against historical eval families.",
    )
    result = ExternalSourceResult(stats=stats)
    present_cands: list[dict[str, Any]] = []
    missing_cands: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        stats.downloaded += 1
        src_rid = str(row.get("idx") or f"timeqa_{idx}")
        question = str(row.get("question", "")).strip()
        full_ctx = str(row.get("context", "")).strip()
        raw_targets = row.get("targets") or []
        level = str(row.get("level", "easy")).strip().lower()

        if not question or len(full_ctx) < 80:
            stats.note_reject("empty_question_or_short_context")
            continue

        # Parse Wikipedia title from `/wiki/Knox_Cunningham#P39#0`
        wiki_title = ""
        if src_rid.startswith("/wiki/"):
            wiki_title = src_rid.removeprefix("/wiki/").split("#", 1)[0].replace("_", " ")

        if eval_screen is not None:
            overlap = eval_screen.overlap_reason(
                document_text=full_ctx[:1500],
                title=wiki_title or None,
                check_title=bool(wiki_title),
            )
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        non_empty_targets = [str(t).strip() for t in raw_targets if str(t).strip()]
        fam_key = f"timeqa:{normalize_title_key(wiki_title or src_rid).replace(' ', '_')[:48]}"
        rec_id = make_stable_id(TIMEQA_DATASET, TIMEQA_REVISION, src_rid)

        # Case 1: Explicit temporal unanswerable (`targets == [""]` or `[]`)
        if not non_empty_targets:
            # Extract year anchors from question so the window keeps relevant temporal context
            year_anchors = re.findall(r"\b\d{4}\b", question)
            doc_text = _window_timeqa_context(full_ctx, year_anchors)
            doc_id = make_doc_id(TIMEQA_DATASET, "en", src_rid, doc_text)
            instr = f"{question} Return the exact answer for the specified time period, or null if not stated."
            stats.candidate += 1
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=src_rid,
                source_dataset=TIMEQA_DATASET,
                source_revision=TIMEQA_REVISION,
                source_split="train",
                source_license=TIMEQA_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=doc_text,
                field_name="temporal_answer",
                field_type="text",
                field_instructions=instr,
                field_spec={"name": "temporal_answer", "type": "text", "nullable": True, "instructions": instr},
                expected_status="missing",
                expected_value=None,
                evidence_spans=[],
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="temporal_relation",
                semantic_skills=["temporal_relation", "distractor_missingness"],
                schema_family="timeqa_temporal_missing",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="timeqa_explicit_unanswerable_period",
                verification_tier="silver",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:timeqa",
                difficulty="hard",
                provenance={"wiki_title": wiki_title, "timeqa_level": level},
            )
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            else:
                missing_cands.append(slot)
            continue

        # Case 2: Present answer(s)
        doc_text = _window_timeqa_context(full_ctx, non_empty_targets)
        doc_id = make_doc_id(TIMEQA_DATASET, "en", src_rid, doc_text)
        stats.candidate += 1

        if len(non_empty_targets) == 1:
            ans = non_empty_targets[0]
            # Check if full ISO date
            iso = parse_surface_date_to_iso(ans)
            if iso is not None:
                ev_d = find_date_evidence_span(doc_text, iso)
                if ev_d is not None:
                    instr = f"{question} Return the date as YYYY-MM-DD."
                    slot, errs = build_slot_dict(
                        record_id=rec_id,
                        document_id=doc_id,
                        source_record_id=src_rid,
                        source_dataset=TIMEQA_DATASET,
                        source_revision=TIMEQA_REVISION,
                        source_split="train",
                        source_license=TIMEQA_LICENSE,
                        commercial_allowed=True,
                        redistribution_allowed=True,
                        document_text=doc_text,
                        field_name="temporal_date",
                        field_type="date",
                        field_instructions=instr,
                        field_spec={"name": "temporal_date", "type": "date", "nullable": True, "instructions": instr},
                        expected_status="present",
                        expected_value=iso,
                        evidence_spans=[ev_d],
                        language="en",
                        document_genre="encyclopedic_article_excerpt",
                        semantic_skill="temporal_relation",
                        semantic_skills=["temporal_relation", "competing_dates"],
                        schema_family="timeqa_temporal_date",
                        family_key=fam_key,
                        annotation_provenance="upstream_human_annotation",
                        admission_tier="qualified_upstream_human",
                        verification_method="timeqa_date_span_replay",
                        verification_tier="gold",
                        reservoir_category="C_natural_upstream_human",
                        pool_origin="external:timeqa",
                        difficulty="hard" if level == "hard" else "medium",
                        provenance={"wiki_title": wiki_title, "timeqa_level": level},
                    )
                    if errs or slot is None:
                        stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                    else:
                        present_cands.append(slot)
                    continue

            ev = find_evidence_span(doc_text, ans, case_insensitive=True)
            if ev is None or len(ev.text) > 120:
                stats.note_reject("timeqa_target_not_verbatim_in_window")
                continue
            instr = f"{question} Copy the exact answer span for the specified time period."
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=src_rid,
                source_dataset=TIMEQA_DATASET,
                source_revision=TIMEQA_REVISION,
                source_split="train",
                source_license=TIMEQA_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=doc_text,
                field_name="temporal_answer",
                field_type="text",
                field_instructions=instr,
                field_spec={"name": "temporal_answer", "type": "text", "nullable": True, "instructions": instr},
                expected_status="present",
                expected_value=ev.text,
                evidence_spans=[ev],
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="temporal_relation",
                schema_family="timeqa_temporal_text",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="timeqa_exact_span_replay",
                verification_tier="gold",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:timeqa",
                difficulty="hard" if level == "hard" else "medium",
                provenance={"wiki_title": wiki_title, "timeqa_level": level},
            )
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            else:
                present_cands.append(slot)
        else:
            found: list[tuple[int, str, EvidenceSpanRecord]] = []
            ok = True
            for t in non_empty_targets[:8]:
                ev = find_evidence_span(doc_text, t, case_insensitive=True)
                if ev is None or len(ev.text) > 100:
                    ok = False
                    break
                found.append((ev.start, ev.text, ev))
            if not ok or len(found) < 2:
                stats.note_reject("timeqa_multi_target_not_verbatim")
                continue
            found.sort(key=lambda x: x[0])
            instr = f"{question} Return all exact matching answers for the specified time period in source order."
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=src_rid,
                source_dataset=TIMEQA_DATASET,
                source_revision=TIMEQA_REVISION,
                source_split="train",
                source_license=TIMEQA_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=doc_text,
                field_name="temporal_answers",
                field_type="list",
                field_instructions=instr,
                field_spec={
                    "name": "temporal_answers",
                    "type": "list",
                    "items": "text",
                    "ordered": True,
                    "nullable": True,
                    "instructions": instr,
                },
                expected_status="present",
                expected_value=[x[1] for x in found],
                evidence_spans=[x[2] for x in found],
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="temporal_relation",
                semantic_skills=["temporal_relation", "multi_span_list"],
                schema_family="timeqa_temporal_list",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="timeqa_multi_span_replay",
                verification_tier="gold",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:timeqa",
                difficulty="hard",
                provenance={"wiki_title": wiki_title, "timeqa_level": level},
            )
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            else:
                present_cands.append(slot)

    rng = random.Random(seed)
    rng.shuffle(present_cands)
    rng.shuffle(missing_cands)
    chosen = present_cands[:max_present] + missing_cands[:max_missing]
    result.admitted.extend(chosen)
    stats.admitted += len(chosen)
    return result


# ---------------------------------------------------------------------------
# 4. SQuAD v2 (local train JSON, strictly eval-screened)
# ---------------------------------------------------------------------------

def convert_squad_v2_local(
    squad_json_path: Path,
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_present: int = 800,
    max_missing: int = 600,
    seed: int = 1909,
) -> ExternalSourceResult:
    """Convert eval-screened SQuAD v2 train records (answerable + adversarial unanswerable)."""
    stats = SourceConversionStats(
        source_key="squad_v2",
        source_dataset=SQUAD_DATASET,
        source_revision=SQUAD_REVISION,
        source_split="train",
        source_license=SQUAD_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="CC-BY-SA-4.0 SQuAD v2 train only; strictly screened against Phase 16/18 eval articles.",
    )
    result = ExternalSourceResult(stats=stats)
    if not squad_json_path.is_file():
        stats.note_reject("local_squad_file_missing")
        return result

    raw = json.loads(squad_json_path.read_text(encoding="utf-8"))
    present_cands: list[dict[str, Any]] = []
    missing_cands: list[dict[str, Any]] = []

    for article in raw.get("data", []):
        title = str(article.get("title", "")).strip()
        for para in article.get("paragraphs", []):
            context = str(para.get("context", "")).strip()
            if len(context) < 50 or len(context) > 6500:
                continue
            if eval_screen is not None:
                overlap = eval_screen.overlap_reason(document_text=context, title=title, check_title=True)
                if overlap is not None:
                    n_qas = len(para.get("qas", []))
                    stats.downloaded += n_qas
                    stats.eval_screened_out += n_qas
                    stats.rejection_reasons[overlap] = stats.rejection_reasons.get(overlap, 0) + n_qas
                    stats.rejected += n_qas
                    continue

            fam_key = f"squad:{normalize_title_key(title).replace(' ', '_')[:48]}"
            doc_id = make_doc_id(SQUAD_DATASET, "en", title, context)

            for qa in para.get("qas", []):
                stats.downloaded += 1
                qid = str(qa.get("id", ""))
                question = str(qa.get("question", "")).strip()
                impossible = bool(qa.get("is_impossible", False))
                answers = list(qa.get("answers") or [])
                if not question or not qid:
                    stats.note_reject("empty_question_or_id")
                    continue

                rec_id = make_stable_id(SQUAD_DATASET, SQUAD_REVISION, qid)
                stats.candidate += 1

                if impossible:
                    if answers:
                        stats.note_reject("impossible_with_answers")
                        continue
                    instr = f"{question} Copy the exact answer span from the passage, or return null if not answered."
                    slot, errs = build_slot_dict(
                        record_id=rec_id,
                        document_id=doc_id,
                        source_record_id=qid,
                        source_dataset=SQUAD_DATASET,
                        source_revision=SQUAD_REVISION,
                        source_split="train",
                        source_license=SQUAD_LICENSE,
                        commercial_allowed=True,
                        redistribution_allowed=True,
                        document_text=context,
                        field_name="answer",
                        field_type="text",
                        field_instructions=instr,
                        field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": instr},
                        expected_status="missing",
                        expected_value=None,
                        evidence_spans=[],
                        language="en",
                        document_genre="encyclopedic_article_excerpt",
                        semantic_skill="distractor_missingness",
                        semantic_skills=["distractor_missingness", "extractive_qa"],
                        schema_family="squad_v2_extractive",
                        family_key=fam_key,
                        annotation_provenance="upstream_human_annotation",
                        admission_tier="qualified_upstream_human",
                        verification_method="squad_v2_adversarial_unanswerable",
                        verification_tier="silver",
                        reservoir_category="C_natural_upstream_human",
                        pool_origin="external:squad_v2",
                        difficulty="hard",
                        provenance={"source_title": title, "is_impossible": True},
                    )
                    if errs or slot is None:
                        stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                    else:
                        missing_cands.append(slot)
                else:
                    if not answers:
                        stats.note_reject("answerable_without_answers")
                        continue
                    ans_text = str(answers[0].get("text", "")).strip()
                    ans_start = int(answers[0].get("answer_start", -1))
                    ans_end = ans_start + len(ans_text)
                    if ans_start < 0 or ans_end > len(context) or context[ans_start:ans_end] != ans_text or len(ans_text) > 120:
                        stats.note_reject("squad_offset_mismatch_or_too_long")
                        continue
                    ev = EvidenceSpanRecord(start=ans_start, end=ans_end, text=ans_text)
                    alts = list(dict.fromkeys(str(a.get("text", "")).strip() for a in answers[1:] if str(a.get("text", "")).strip()))
                    instr = f"{question} Copy the exact answer span from the passage, or return null if not answered."
                    slot, errs = build_slot_dict(
                        record_id=rec_id,
                        document_id=doc_id,
                        source_record_id=qid,
                        source_dataset=SQUAD_DATASET,
                        source_revision=SQUAD_REVISION,
                        source_split="train",
                        source_license=SQUAD_LICENSE,
                        commercial_allowed=True,
                        redistribution_allowed=True,
                        document_text=context,
                        field_name="answer",
                        field_type="text",
                        field_instructions=instr,
                        field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": instr},
                        expected_status="present",
                        expected_value=ans_text,
                        accepted_alternatives=alts,
                        evidence_spans=[ev],
                        language="en",
                        document_genre="encyclopedic_article_excerpt",
                        semantic_skill="extractive_qa",
                        schema_family="squad_v2_extractive",
                        family_key=fam_key,
                        annotation_provenance="upstream_human_annotation",
                        admission_tier="qualified_upstream_human",
                        verification_method="squad_v2_exact_offset_replay",
                        verification_tier="silver",
                        reservoir_category="C_natural_upstream_human",
                        pool_origin="external:squad_v2",
                        difficulty="medium",
                        provenance={"source_title": title, "is_impossible": False},
                    )
                    if errs or slot is None:
                        stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                    else:
                        present_cands.append(slot)

    rng = random.Random(seed)
    rng.shuffle(present_cands)
    rng.shuffle(missing_cands)
    chosen = present_cands[:max_present] + missing_cands[:max_missing]
    result.admitted.extend(chosen)
    stats.admitted += len(chosen)
    return result


# ---------------------------------------------------------------------------
# 5. Corrected TyDi QA (local parquet, 9 languages, deterministic offset repair)
# ---------------------------------------------------------------------------

def repair_tydi_offset(context: str, answer: str, raw_start: int) -> tuple[EvidenceSpanRecord | None, str]:
    """Deterministically replay or repair a TyDi QA answer offset.

    Returns `(span, method)`:
    - Exact original char offset -> `"exact"`
    - Exact UTF-8 byte offset -> `"utf8_byte_exact"`
    - Unique substring within genuine multibyte UTF-8 shift bound -> `"utf8_unique_shift_verified"`
    - Otherwise `(None, reason)` -> must be quarantined!
    """
    end = raw_start + len(answer)
    if 0 <= raw_start and end <= len(context) and context[raw_start:end] == answer:
        return EvidenceSpanRecord(start=raw_start, end=end, text=answer), "exact"

    # Try exact UTF-8 byte offset decode
    ctx_bytes = context.encode("utf-8")
    if 0 <= raw_start <= len(ctx_bytes):
        try:
            char_pos = len(ctx_bytes[:raw_start].decode("utf-8"))
            if context[char_pos : char_pos + len(answer)] == answer:
                return EvidenceSpanRecord(start=char_pos, end=char_pos + len(answer), text=answer), "utf8_byte_exact"
        except UnicodeDecodeError:
            pass

    # If answer occurs UNIQUELY in context and falls within the multibyte UTF-8 shift bound, repair deterministically
    if answer and context.count(answer) == 1:
        pos = context.find(answer)
        if pos != -1:
            byte_extra = len(context[:pos].encode("utf-8")) - pos
            # Multibyte offset bug pushes raw_start ahead of pos by <= byte_extra (allow tiny +/-6 margin for NFC/WS)
            if 0 <= (raw_start - pos) <= byte_extra + 6 or abs(raw_start - pos) <= 4:
                return EvidenceSpanRecord(start=pos, end=pos + len(answer), text=answer), "utf8_unique_shift_verified"

    return None, "unrepaired_or_ambiguous_offset"


def convert_tydiqa_local(
    tydi_parquet_path: Path,
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_per_language: int = 250,
    max_quarantined_sample: int = 300,
    seed: int = 1910,
) -> ExternalSourceResult:
    """Convert local TyDi QA train parquet with deterministic offset repair & strict HTML/ambiguous quarantine."""
    stats = SourceConversionStats(
        source_key="tydiqa",
        source_dataset=TYDI_DATASET,
        source_revision=TYDI_REVISION,
        source_split="train",
        source_license=TYDI_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes=(
            "CC-BY-4.0 Google Research TyDi QA (9 native languages); HTML-contaminated and "
            "ambiguous-offset rows kept strictly quarantined; screened against Phase 16 eval splits."
        ),
    )
    result = ExternalSourceResult(stats=stats)
    if not tydi_parquet_path.is_file():
        stats.note_reject("local_tydi_file_missing")
        return result

    import pyarrow.parquet as pq

    rows = pq.read_table(tydi_parquet_path).to_pylist()
    by_lang: dict[str, list[dict[str, Any]]] = {}
    quarantined_sample: list[dict[str, Any]] = []

    for row in rows:
        stats.downloaded += 1
        src_id = str(row.get("id", ""))
        context = str(row.get("context", ""))
        question = str(row.get("question", "")).strip()
        title = str(row.get("title", "")).strip()
        answers = row.get("answers") or {}
        ans_texts = list(answers.get("text") or [])
        ans_starts = list(answers.get("answer_start") or [])

        lang_prefix = src_id.split("-", 1)[0].lower()
        lang = TYDI_LANGUAGES.get(lang_prefix)
        if lang is None or not question or not ans_texts or len(ans_texts) != len(ans_starts):
            stats.note_reject("malformed_tydi_row")
            continue

        if len(context) < 40 or len(context) > 6500:
            stats.note_reject("passage_length_out_of_bounds")
            continue

        if eval_screen is not None:
            overlap = eval_screen.overlap_reason(document_text=context, title=title, check_title=True)
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        fam_key = f"tydi:{lang}:{normalize_title_key(title or src_id).replace(' ', '_')[:40]}"
        doc_id = make_doc_id(TYDI_DATASET, lang, title, context)
        rec_id = make_stable_id(TYDI_DATASET, TYDI_REVISION, src_id)
        ans_text = str(ans_texts[0])
        raw_start = int(ans_starts[0])

        html_bad = has_html_markup(context)
        repaired_span, repair_method = repair_tydi_offset(context, ans_text, raw_start)
        stats.candidate += 1

        if html_bad or repaired_span is None:
            q_reasons = []
            if html_bad:
                q_reasons.append("source_context_contains_html_markup")
            if repaired_span is None:
                q_reasons.append(f"tydiqa_{repair_method}")
            reason_str = ";".join(q_reasons)
            stats.note_quarantine(reason_str)
            if len(quarantined_sample) < max_quarantined_sample and ans_text.strip():
                q_slot, q_errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_id,
                    source_dataset=TYDI_DATASET,
                    source_revision=TYDI_REVISION,
                    source_split="train",
                    source_license=TYDI_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=context,
                    field_name="answer",
                    field_type="text",
                    field_instructions=question,
                    field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": question},
                    expected_status="present",
                    expected_value=ans_text,
                    evidence_spans=[repaired_span] if repaired_span is not None else [],
                    language=lang,
                    document_genre="encyclopedic_article_excerpt",
                    semantic_skill="multilingual_extraction",
                    schema_family="tydiqa_quarantined",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="quarantined",
                    verification_method="tydiqa_quarantined",
                    verification_tier="bronze",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:tydiqa",
                    partition_role="quarantined",
                    quarantine_reason=reason_str,
                    provenance={"source_title": title, "raw_answer_start": raw_start},
                )
                if not q_errs and q_slot is not None:
                    quarantined_sample.append(q_slot)
            continue

        if len(repaired_span.text) > 120 or not repaired_span.text.strip():
            stats.note_reject("tydiqa_answer_empty_or_too_long")
            continue

        instr = f"{question} Copy the exact answer span from the passage."
        slot, errs = build_slot_dict(
            record_id=rec_id,
            document_id=doc_id,
            source_record_id=src_id,
            source_dataset=TYDI_DATASET,
            source_revision=TYDI_REVISION,
            source_split="train",
            source_license=TYDI_LICENSE,
            commercial_allowed=True,
            redistribution_allowed=True,
            document_text=context,
            field_name="answer",
            field_type="text",
            field_instructions=instr,
            field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": instr},
            expected_status="present",
            expected_value=repaired_span.text,
            evidence_spans=[repaired_span],
            language=lang,
            document_genre="encyclopedic_article_excerpt",
            semantic_skill="multilingual_extraction" if lang != "en" else "extractive_qa",
            semantic_skills=["multilingual_extraction", "extractive_qa"],
            schema_family="tydiqa_multilingual",
            family_key=fam_key,
            annotation_provenance="upstream_human_annotation",
            admission_tier="qualified_upstream_human",
            verification_method=f"tydiqa_{repair_method}_replay",
            verification_tier="gold" if repair_method == "exact" else "silver",
            reservoir_category="C_natural_upstream_human",
            pool_origin="external:tydiqa",
            difficulty="medium" if lang == "en" else "hard",
            provenance={
                "source_title": title,
                "raw_answer_start": raw_start,
                "repaired_answer_start": repaired_span.start,
                "offset_repair_method": repair_method,
            },
        )
        if errs or slot is None:
            stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            continue
        by_lang.setdefault(lang, []).append(slot)

    rng = random.Random(seed)
    for lang in sorted(by_lang):
        items = by_lang[lang]
        # Prefer repaired + clean mix deterministically
        rng.shuffle(items)
        chosen = items[:max_per_language]
        result.admitted.extend(chosen)
        stats.admitted += len(chosen)

    result.quarantined.extend(quarantined_sample)
    return result


# ---------------------------------------------------------------------------
# 6. Preserved Quarantine Audits: ContractNLI & CUAD
# ---------------------------------------------------------------------------

def build_preserved_quarantine_results() -> list[ExternalSourceResult]:
    """Document preserved license/rights quarantines for ContractNLI and CUAD (zero admitted)."""
    contract_nli_stats = SourceConversionStats(
        source_key="contract_nli",
        source_dataset=CONTRACTNLI_DATASET,
        source_revision=CONTRACTNLI_REVISION,
        source_split="train",
        source_license=CONTRACTNLI_LICENSE,
        commercial_allowed=False,
        redistribution_allowed=False,
        rights_notes=(
            "QUARANTINED: Upstream license is CC-BY-NC-SA-4.0 (Non-Commercial) and underlying "
            "commercial NDA contracts lack resolved redistribution/training rights. Excluded from admitted pools."
        ),
    )
    contract_nli_stats.note_quarantine("non_commercial_license_cc_by_nc_sa_4_0;commercial_nda_source_rights_unresolved")

    cuad_stats = SourceConversionStats(
        source_key="cuad",
        source_dataset="The-Atticus-Project/cuad",
        source_revision=CUAD_REVISION,
        source_split="train",
        source_license="CC-BY-4.0 (CUAD annotations); underlying EDGAR/commercial contract source rights unresolved",
        commercial_allowed=False,
        redistribution_allowed=False,
        rights_notes=(
            "QUARANTINED (Phase 16 decision preserved): Underlying commercial contract document rights "
            "remain unresolved; excluded from admitted training pools."
        ),
    )
    cuad_stats.note_quarantine("source_document_rights_unresolved")

    return [
        ExternalSourceResult(stats=contract_nli_stats),
        ExternalSourceResult(stats=cuad_stats),
    ]
