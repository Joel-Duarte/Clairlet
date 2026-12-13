"""Phase 16 adapters for public extractive QA candidate sources.

These adapters preserve upstream QA semantics and evidence. They do not claim
that converting a question into a Clairlet field independently verifies the
upstream annotation or the absence of an answer.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zipfile
from collections.abc import Iterable, Iterator
from csv import DictReader
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    SplitName,
    ValueStatus,
    VerificationTier,
)

SQUAD_REVISION = "v2.0"
TYDI_REVISION = "da78f23f9119363459acbaf46bf89426ff26c259"
TYDI_LANGUAGES = {
    "arabic": "ar",
    "bengali": "bn",
    "english": "en",
    "finnish": "fi",
    "indonesian": "id",
    "korean": "ko",
    "russian": "ru",
    "swahili": "sw",
    "telugu": "te",
}
CUAD_REVISION = "7aad649183846688381a147eeb3601aff590fe4a"


def _stable_id(source: str, source_id: str) -> str:
    return hashlib.sha256(f"{source}:{source_id}".encode()).hexdigest()


def _doc_id(source: str, language: str, title: str, text: str) -> str:
    digest = hashlib.sha256(f"{source}:{language}:{title}:{text}".encode()).hexdigest()
    return f"{source}:{digest}"


def _span(text: str, answer: str, start: int) -> SourceSpan:
    end = start + len(answer)
    if start < 0 or end > len(text) or text[start:end] != answer:
        raise ValueError(f"Evidence mismatch at [{start}:{end}]")
    return SourceSpan(start=start, end=end, text=answer)


def adapt_squad(row: dict[str, Any], *, split: str = "train") -> CanonicalRecord:
    """Convert one SQuAD 2.0 row, retaining impossible rows as candidates."""
    context = str(row["context"])
    question = str(row["question"])
    answers = row.get("answers", {})
    if isinstance(answers, list):
        answer_texts = [str(answer["text"]) for answer in answers]
        answer_starts = [int(answer["answer_start"]) for answer in answers]
    else:
        answer_texts = list(answers.get("text", []))
        answer_starts = list(answers.get("answer_start", []))
    impossible = bool(row.get("is_impossible", not answer_texts))
    if impossible and answer_texts:
        raise ValueError("SQuAD row is marked impossible but includes answers")
    if not impossible and (not answer_texts or len(answer_texts) != len(answer_starts)):
        raise ValueError("SQuAD answer text/offset lists are empty or misaligned")

    spans = [_span(context, str(answer), int(start)) for answer, start in zip(answer_texts, answer_starts)]
    unique_answers = list(dict.fromkeys(str(answer) for answer in answer_texts))
    label = FieldLabel(
        value=None if impossible else unique_answers[0],
        status=ValueStatus.MISSING if impossible else ValueStatus.PRESENT,
        accepted_alternatives=unique_answers[1:],
        evidence_spans=spans,
        verification_tier=VerificationTier.SILVER,
        verification_method=(
            "upstream_adversarial_unanswerable_annotation"
            if impossible
            else "upstream_crowd_annotation_offset_replay"
        ),
        notes="Upstream annotation; Clairlet conversion is not independently adjudicated.",
    )
    title = str(row.get("title", ""))
    rid = str(row["id"])
    return CanonicalRecord(
        record_id=_stable_id("rajpurkar/squad_v2", rid),
        document_id=_doc_id("rajpurkar/squad_v2", "en", title, context),
        source_dataset="rajpurkar/squad_v2",
        source_record_id=rid,
        source_revision=SQUAD_REVISION,
        source_split=split,
        source_license="CC-BY-SA-4.0 (dataset); Wikipedia source text retains upstream terms",
        commercial_allowed=True,
        redistribution_allowed=True,
        provenance={
            "upstream_publisher": "Pranav Rajpurkar et al.",
            "dataset_version": "2.0",
            "question_origin": "crowdsourced; adversarial unanswerables in train",
            "document_origin": "Wikipedia excerpt",
            "upstream_is_impossible": impossible,
            "source_title": title,
            "adaptation": "question_to_independent_text_field",
            "rights_note": "Share-alike and attribution obligations apply; source work rights remain relevant.",
        },
        document_text=context,
        language="en",
        document_category="encyclopedic_article_excerpt",
        schema_family="extractive_qa",
        fields={"answer": FieldSpec(name="answer", type=FieldType.TEXT, instructions=question)},
        original_labels={"answer": label},
        verification_method=(
            "upstream_adversarial_unanswerable_annotation"
            if impossible
            else "upstream_annotation_and_offset_replay"
        ),
        verification_tier=VerificationTier.SILVER,
        split=SplitName.TRAIN if split == "train" else SplitName.UNASSIGNED,
        split_group_id=f"squad:{title}",
        quarantined=False,
    )


def _tydi_language(example_id: str) -> str:
    for language, code in TYDI_LANGUAGES.items():
        if example_id.startswith(f"{language}-"):
            return code
    raise ValueError(f"Unknown TyDi language prefix in {example_id!r}")


def adapt_tydi(row: dict[str, Any], *, split: str = "train") -> CanonicalRecord:
    """Convert a TyDi QA secondary-task row with HF-normalized character offsets."""
    context = str(row["context"])
    question = str(row["question"])
    answers = row.get("answers", {})
    answer_texts = list(answers.get("text", []))
    answer_starts = list(answers.get("answer_start", []))
    if not answer_texts or len(answer_texts) != len(answer_starts):
        raise ValueError("TyDi row has no aligned answer text and offset")
    try:
        spans = [_span(context, str(answer), int(start)) for answer, start in zip(answer_texts, answer_starts)]
        offsets_valid = True
    except ValueError:
        spans = []
        offsets_valid = False
    unique_answers = list(dict.fromkeys(str(answer) for answer in answer_texts))
    source_id = str(row["id"])
    language = _tydi_language(source_id)
    title = str(row.get("title", ""))
    has_html_markup = bool(re.search(r"<\s*/?\s*[A-Za-z][^>]*>", context))
    return CanonicalRecord(
        record_id=_stable_id("google-research-datasets/tydiqa", source_id),
        document_id=_doc_id("google-research-datasets/tydiqa", language, title, context),
        source_dataset="google-research-datasets/tydiqa",
        source_record_id=source_id,
        source_revision=TYDI_REVISION,
        source_split=split,
        source_license="CC-BY-4.0 (dataset); Wikipedia source text retains upstream terms",
        commercial_allowed=True,
        redistribution_allowed=True,
        provenance={
            "upstream_publisher": "Google Research",
            "task": "secondary_task/gold passage",
            "question_origin": "native-language information-seeking question; not translated",
            "document_origin": "Wikipedia article snapshot",
            "source_context_contains_html_markup": has_html_markup,
            "source_title": title,
            "adaptation": "question_to_independent_text_field",
            "rights_note": "Attribution applies; source work rights remain relevant.",
        },
        document_text=context,
        language=language,
        document_category="encyclopedic_article_excerpt",
        schema_family="extractive_qa",
        fields={"answer": FieldSpec(name="answer", type=FieldType.TEXT, instructions=question)},
        original_labels={
            "answer": FieldLabel(
                value=unique_answers[0],
                status=ValueStatus.PRESENT,
                accepted_alternatives=unique_answers[1:],
                evidence_spans=spans,
                verification_tier=VerificationTier.SILVER if offsets_valid else VerificationTier.BRONZE,
                verification_method=(
                    "upstream_human_annotation_offset_replay"
                    if offsets_valid
                    else "upstream_annotation_offset_replay_failed"
                ),
                notes="Upstream annotation; Clairlet conversion is not independently adjudicated.",
            )
        },
        verification_method=(
            "upstream_annotation_and_offset_replay"
            if offsets_valid
            else "upstream_annotation_offset_replay_failed"
        ),
        verification_tier=VerificationTier.SILVER if offsets_valid else VerificationTier.BRONZE,
        split=SplitName.TRAIN if split == "train" else SplitName.UNASSIGNED,
        split_group_id=f"tydi:{language}:{title}",
        quarantined=not offsets_valid or has_html_markup,
        quarantine_reason=(
            ";".join(
                reason
                for condition, reason in (
                    (not offsets_valid, "upstream_answer_offset_did_not_replay"),
                    (has_html_markup, "source_context_contains_html_markup"),
                )
                if condition
            )
            or None
        ),
    )


def adapt_cuad(
    row: dict[str, Any],
    *,
    category_description: str,
    split: str = "train",
) -> CanonicalRecord:
    """Convert one CUAD legal-review annotation while preserving its split and rights gate."""
    context = str(row["context"])
    source_id = str(row["id"])
    question = str(row["question"])
    category = source_id.split("__", 1)[-1]
    category = re.sub(r"_\d+$", "", category)
    field_name = re.sub(r"[^a-zA-Z0-9]+", "_", category).strip("_").lower()
    if not field_name:
        raise ValueError(f"CUAD record lacks a parseable category: {source_id}")
    answer_texts = [str(answer["text"]) for answer in row.get("answers", [])]
    answer_starts = [int(answer["answer_start"]) for answer in row.get("answers", [])]
    impossible = bool(row.get("is_impossible", not answer_texts))
    if impossible and answer_texts:
        raise ValueError("CUAD row is marked impossible but includes answers")
    if not impossible and (not answer_texts or len(answer_texts) != len(answer_starts)):
        raise ValueError("CUAD answer texts and offsets are empty or misaligned")
    try:
        spans = [_span(context, answer, start) for answer, start in zip(answer_texts, answer_starts)]
        offsets_valid = True
    except ValueError:
        spans = []
        offsets_valid = False
    title = str(row["title"])
    source_revision = CUAD_REVISION
    return CanonicalRecord(
        record_id=_stable_id("The-Atticus-Project/cuad", source_id),
        document_id=_doc_id("The-Atticus-Project/cuad", "en", title, context),
        source_dataset="The-Atticus-Project/cuad",
        source_record_id=source_id,
        source_revision=source_revision,
        source_split=split,
        source_license="CC-BY-4.0 (CUAD dataset); underlying contract rights unresolved",
        commercial_allowed=False,
        redistribution_allowed=False,
        provenance={
            "upstream_publisher": "The Atticus Project",
            "source_title": title,
            "category": category,
            "upstream_question": question,
            "question_origin": "expert-annotated legal contract review",
            "document_origin": "commercial contract; document-level rights not independently established",
            "adaptation": "annotated clause spans to independent list-of-text field",
            "dataset_license_basis": "Atticus Project current dataset page declares CC BY 4.0",
            "rights_gate": "quarantined until contract-source rights are resolved",
        },
        document_text=context,
        language="en",
        document_category="commercial_contract",
        schema_family="cuad_legal_clause",
        fields={
            field_name: FieldSpec(
                name=field_name,
                type=FieldType.LIST,
                instructions=(
                    f"{question} Category definition: {category_description.strip()} "
                    "Return every matching clause excerpt as exact source text, in source order."
                ),
                nullable=True,
                items={"type": "text"},
                ordered=True,
            )
        },
        original_labels={
            field_name: FieldLabel(
                value=None if impossible else answer_texts,
                status=ValueStatus.MISSING if impossible else ValueStatus.PRESENT,
                evidence_spans=spans,
                verification_tier=VerificationTier.BRONZE if not offsets_valid else VerificationTier.GOLD,
                verification_method=(
                    "upstream_expert_annotation"
                    if impossible and offsets_valid
                    else "upstream_expert_annotation_offset_replay"
                    if offsets_valid
                    else "upstream_expert_annotation_offset_replay_failed"
                ),
                notes="Expert annotation provenance; no independent Clairlet semantic adjudication.",
            )
        },
        verification_method=(
            "upstream_expert_annotation"
            if impossible and offsets_valid
            else "upstream_expert_annotation_offset_replay"
            if offsets_valid
            else "upstream_expert_annotation_offset_replay_failed"
        ),
        verification_tier=VerificationTier.GOLD if offsets_valid else VerificationTier.BRONZE,
        split=SplitName.TRAIN if split == "train" else SplitName.UNASSIGNED,
        split_group_id=f"cuad:{title}",
        quarantined=True,
        quarantine_reason=(
            "source_document_rights_unresolved"
            if offsets_valid
            else "source_document_rights_unresolved;upstream_answer_offset_did_not_replay"
        ),
    )


def read_squad(path: Path) -> Iterator[CanonicalRecord]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("version") != SQUAD_REVISION:
        raise ValueError(f"Unexpected SQuAD version: {raw.get('version')!r}")
    for article in raw["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                yield adapt_squad({**qa, "context": paragraph["context"], "title": article["title"]})


def read_tydi(path: Path) -> Iterator[CanonicalRecord]:
    table = pq.read_table(path)
    for row in table.to_pylist():
        yield adapt_tydi(row)


def read_cuad(zip_path: Path, descriptions_path: Path) -> Iterator[CanonicalRecord]:
    """Read only CUAD's `train_separate_questions.json`; never open `test.json`."""
    descriptions = {}
    with descriptions_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in DictReader(handle):
            key = row["Category (incl. context and answer)"].removeprefix("Category: ").strip()
            descriptions[key] = row["Description"].removeprefix("Description: ").strip()
    with zipfile.ZipFile(zip_path) as archive:
        raw = json.loads(archive.read("train_separate_questions.json"))
    if raw.get("version") != "aok_v1.0":
        raise ValueError(f"Unexpected CUAD version: {raw.get('version')!r}")
    for article in raw["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                category = re.sub(r"_\d+$", "", str(qa["id"]).split("__", 1)[-1])
                yield adapt_cuad(
                    {**qa, "context": paragraph["context"], "title": article["title"]},
                    category_description=descriptions.get(category, qa["question"]),
                )


def stratified_sample(
    records: Iterable[CanonicalRecord], *, limit_per_language: int, seed: int
) -> list[CanonicalRecord]:
    """Deterministically sample one question per document excerpt and language."""
    randomizer = random.Random(seed)
    by_language: dict[str, dict[str, list[CanonicalRecord]]] = {}
    for record in records:
        if record.quarantined:
            continue
        excerpts = by_language.setdefault(record.language, {})
        excerpts.setdefault(record.document_id, []).append(record)
    selected: list[CanonicalRecord] = []
    for language in sorted(by_language):
        groups = list(by_language[language].values())
        randomizer.shuffle(groups)
        selected.extend(group[0] for group in groups[:limit_per_language])
    return selected


def write_jsonl(path: Path, records: Iterable[CanonicalRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
            count += 1
    return count
