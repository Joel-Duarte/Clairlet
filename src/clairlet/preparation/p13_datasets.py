"""Fresh, strictly family-separated Phase 13 evaluation cohorts across three strata.

Strata (tagged via `record.provenance["stratum"]` and reported separately):
1. `natural_document`: Real unmodified corpora never ingested into Clairlet v1–v5
   (`mteb/scifact` PubMed abstracts, `hotpotqa/hotpot_qa` Wikipedia validation articles,
   `mteb/fiqa` personal-finance posts) with deterministic, span-verified targets.
2. `external_generated`: Completely unseen external benchmark (`fastino/fast-decisions`
   email triage, zero rows in Clairlet v1–v5) plus unused non-train records from
   `data/v5/dev_canonical.parquet` (`tasksource/procedural-extraction` in search/cal only).
3. `authored_fixture`: Structurally distinct domain families across 11 languages
   (`en`, `de`, `fr`, `es`, `it`, `pt`, `pl`, `nl`, `ja`, `zh`, `ko`) with complete
   counterfactual pairs (including affirmative/negated/absent/distractor Boolean pairs),
   prospective explicit-pattern list contracts, separate semantic lists, and comprehensive
   duration contracts (elapsed, calendar, multilingual, zero, relative, competing, derived
   timestamp intervals with UTC/IANA DST and invalid/ambiguous edge cases).

Every record is strictly `SplitName.VALIDATION` / `SplitName.CALIBRATION` and NEVER
touches the sealed 646-record canonical `test` split.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from clairlet.schemas.canonical import (
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    SplitName,
    ValueStatus,
    VerificationTier,
)

HF_HUB_CACHE = Path.home() / ".cache/huggingface/hub"


def _span_for(doc: str, needle: str) -> list[SourceSpan]:
    """Return exact first SourceSpan if `needle` appears verbatim in `doc`."""
    if not needle:
        return []
    idx = doc.find(needle)
    if idx < 0:
        return []
    return [SourceSpan(start=idx, end=idx + len(needle), text=needle)]


def _spans_for_all(doc: str, needles: list[str]) -> list[SourceSpan]:
    spans: list[SourceSpan] = []
    pos = 0
    for needle in needles:
        idx = doc.find(needle, pos)
        if idx < 0:
            idx = doc.find(needle)
        if idx >= 0:
            spans.append(SourceSpan(start=idx, end=idx + len(needle), text=needle))
            pos = idx + len(needle)
    return spans


def _label(
    value: Any,
    *,
    doc: str = "",
    evidence: str | list[str] | None = None,
    status: ValueStatus = ValueStatus.PRESENT,
    unit: str | None = None,
    notes: str | None = None,
) -> FieldLabel:
    if status != ValueStatus.PRESENT:
        return FieldLabel(
            value=None,
            status=status,
            verification_tier=VerificationTier.GOLD,
            verification_method="p13_deterministic_gold",
            unit=unit,
            notes=notes,
        )
    spans: list[SourceSpan] = []
    if doc and isinstance(evidence, str):
        spans = _span_for(doc, evidence)
    elif doc and isinstance(evidence, list):
        spans = _spans_for_all(doc, evidence)
    return FieldLabel(
        value=value,
        status=ValueStatus.PRESENT,
        evidence_spans=spans,
        verification_tier=VerificationTier.GOLD,
        verification_method="p13_deterministic_gold",
        unit=unit,
        notes=notes,
    )


def _make_record(
    *,
    rec_id: str,
    source_dataset: str,
    source_license: str,
    schema_family: str,
    document_text: str,
    fields: dict[str, FieldSpec],
    labels: dict[str, FieldLabel],
    split: SplitName,
    stratum: str,
    language: str = "en",
    reference_date: str | None = None,
    difficulty: Difficulty = Difficulty.MEDIUM,
    provenance: dict[str, Any] | None = None,
) -> CanonicalRecord:
    doc_hash = hashlib.sha256(f"{source_dataset}|{rec_id}|{document_text}".encode()).hexdigest()[:16]
    prov = {"stratum": stratum, "phase": 13, **(provenance or {})}
    return CanonicalRecord(
        record_id=rec_id,
        document_id=f"p13doc_{doc_hash}",
        source_dataset=source_dataset,
        source_record_id=rec_id,
        source_revision="phase13-v1",
        source_license=source_license,
        document_text=document_text,
        reference_date=reference_date,
        language=language,
        document_category=schema_family,
        schema_family=schema_family,
        generator_family=f"p13:{stratum}",
        difficulty=difficulty,
        fields=fields,
        verified_labels=labels,
        verification_method="p13_deterministic_gold",
        verification_tier=VerificationTier.GOLD,
        split=split,
        split_group_id=str(prov["cf_group"]) if "cf_group" in prov else None,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# Stratum 1: Natural Document Loaders (SciFact, HotpotQA, FiQA — offline cache)
# ---------------------------------------------------------------------------


def load_natural_scifact_studies(split: SplitName, *, limit: int = 10) -> list[CanonicalRecord]:
    """Load unmodified PubMed biomedical abstracts from cached `mteb/scifact`."""
    snap_root = HF_HUB_CACHE / "datasets--mteb--scifact/snapshots"
    corpus_path = next(snap_root.rglob("corpus.jsonl"), None)
    if corpus_path is None:
        raise FileNotFoundError(f"Cached mteb/scifact corpus.jsonl not found under {snap_root}")

    unit_to_iso = {"day": "D", "days": "D", "week": "W", "weeks": "W", "month": "M", "months": "M", "year": "Y", "years": "Y", "hour": "TH", "hours": "TH"}
    records: list[CanonicalRecord] = []
    seen_ids: set[str] = set()

    # Deterministic selection of clean abstracts with an unambiguous explicit "for N <unit>" duration
    # plus 2 abstracts with NO duration expression (testing genuine missingness on natural prose).
    with_dur: list[tuple[dict[str, Any], tuple[str, str], str]] = []
    without_dur: list[dict[str, Any]] = []

    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row["text"]).strip()
        title = str(row["title"]).strip()
        if not (350 <= len(text) <= 1250) or not title:
            continue
        # Count ALL duration-like tokens to avoid competing ambiguous durations
        all_durs = re.findall(r"\b(\d+(?:\.\d+)?)\s+(days?|weeks?|months?|years?|hours?)\b", text, re.I)
        for_durs = re.findall(r"\bfor\s+(\d+(?:\.\d+)?)\s+(days?|weeks?|months?|years?|hours?)\b", text, re.I)
        has_species = None
        if re.search(r"\b(patients|subjects|participants|women|men|adults|humans?)\b", text, re.I):
            has_species = "human"
        elif re.search(r"\b(mice|mouse|murine)\b", text, re.I):
            has_species = "mouse"
        elif re.search(r"\b(rats?|rodents?)\b", text, re.I):
            has_species = "rat"
        if has_species is None:
            continue

        if len(all_durs) == 1 and len(for_durs) == 1 and all_durs[0] == for_durs[0]:
            with_dur.append((row, for_durs[0], has_species))
        elif len(all_durs) == 0 and len(without_dur) < 4:
            without_dur.append({**row, "_species": has_species})

    chosen_present = with_dur[: max(0, limit - 2)]
    chosen_absent = without_dur[:2]

    fields = {
        "article_title": FieldSpec(
            name="article_title",
            type=FieldType.TEXT,
            instructions="Exact title of the biomedical abstract.",
        ),
        "subject_group": FieldSpec(
            name="subject_group",
            type=FieldType.ENUM,
            enum=["human", "mouse", "rat", "other"],
            instructions="Primary experimental or clinical subject species studied in the abstract.",
        ),
        "mentions_placebo": FieldSpec(
            name="mentions_placebo",
            type=FieldType.BOOLEAN,
            instructions="True if the abstract explicitly mentions a placebo control or placebo group; false if it explicitly states no placebo was used; null if placebo is not mentioned.",
        ),
        "intervention_duration": FieldSpec(
            name="intervention_duration",
            type=FieldType.DURATION,
            instructions="Explicit duration of treatment, administration, or follow-up stated in the abstract (ISO 8601 duration).",
            constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
        ),
        "clinical_trial_nct_id": FieldSpec(
            name="clinical_trial_nct_id",
            type=FieldType.TEXT,
            instructions="ClinicalTrials.gov NCT identifier (e.g. NCT01234567) if stated; otherwise null.",
        ),
    }

    for row, (qty, unit_raw), species in chosen_present:
        pmid = str(row["_id"])
        if pmid in seen_ids:
            continue
        seen_ids.add(pmid)
        doc = f"Title: {row['title']}\n\nAbstract:\n{row['text']}"
        code = unit_to_iso[unit_raw.lower()]
        iso_dur = f"P{'T' if code.startswith('T') else ''}{qty}{code[-1]}"
        ev_dur = f"{qty} {unit_raw}"
        has_placebo = bool(re.search(r"\bplacebo\b", doc, re.I))
        nct_m = re.search(r"\bNCT\d{8}\b", doc)
        labels = {
            "article_title": _label(row["title"], doc=doc, evidence=row["title"]),
            "subject_group": _label(species),
            "mentions_placebo": (
                _label(True, doc=doc, evidence="placebo")
                if has_placebo
                else _label(None, status=ValueStatus.MISSING)
            ),
            "intervention_duration": _label(iso_dur, doc=doc, evidence=ev_dur),
            "clinical_trial_nct_id": (
                _label(nct_m.group(0), doc=doc, evidence=nct_m.group(0))
                if nct_m
                else _label(None, status=ValueStatus.MISSING)
            ),
        }
        records.append(
            _make_record(
                rec_id=f"p13_nat_scifact_{pmid}",
                source_dataset="mteb/scifact",
                source_license="CC-BY-4.0",
                schema_family="scifact_pubmed_studies",
                document_text=doc,
                fields=fields,
                labels=labels,
                split=split,
                stratum="natural_document",
                provenance={"upstream_pmid": pmid, "corpus": "mteb/scifact"},
            )
        )

    for row in chosen_absent:
        pmid = str(row["_id"])
        if pmid in seen_ids:
            continue
        seen_ids.add(pmid)
        doc = f"Title: {row['title']}\n\nAbstract:\n{row['text']}"
        has_placebo = bool(re.search(r"\bplacebo\b", doc, re.I))
        nct_m = re.search(r"\bNCT\d{8}\b", doc)
        labels = {
            "article_title": _label(row["title"], doc=doc, evidence=row["title"]),
            "subject_group": _label(row["_species"]),
            "mentions_placebo": (
                _label(True, doc=doc, evidence="placebo")
                if has_placebo
                else _label(None, status=ValueStatus.MISSING)
            ),
            "intervention_duration": _label(None, status=ValueStatus.MISSING),
            "clinical_trial_nct_id": (
                _label(nct_m.group(0), doc=doc, evidence=nct_m.group(0))
                if nct_m
                else _label(None, status=ValueStatus.MISSING)
            ),
        }
        records.append(
            _make_record(
                rec_id=f"p13_nat_scifact_{pmid}",
                source_dataset="mteb/scifact",
                source_license="CC-BY-4.0",
                schema_family="scifact_pubmed_studies",
                document_text=doc,
                fields=fields,
                labels=labels,
                split=split,
                stratum="natural_document",
                provenance={"upstream_pmid": pmid, "corpus": "mteb/scifact"},
            )
        )

    return records[:limit]


def load_natural_hotpot_wiki(
    *,
    mode: str,
    split: SplitName,
    limit: int = 10,
) -> list[CanonicalRecord]:
    """Load unmodified Wikipedia excerpts from cached `hotpotqa/hotpot_qa` validation split.

    `mode` selects strictly disjoint slices & distinct schemas:
      - `entities` (search): verbatim entity text answer + article titles + missing field.
      - `chronology` (calibration): 4-digit year numeric answer + article titles + missing field.
      - `comparison` (confirmation): human yes/no boolean comparison + article titles + missing field.
    """
    import pyarrow.parquet as pq

    snap_root = HF_HUB_CACHE / "datasets--hotpotqa--hotpot_qa/snapshots"
    pq_path = next(snap_root.rglob("validation-*.parquet"), None)
    if pq_path is None:
        raise FileNotFoundError(f"Cached hotpotqa validation parquet not found under {snap_root}")

    tbl = pq.read_table(pq_path, columns=["id", "question", "answer", "supporting_facts", "context"])
    records: list[CanonicalRecord] = []
    used_titles: set[str] = set()

    for i in range(tbl.num_rows):
        if len(records) >= limit:
            break
        hid = str(tbl["id"][i].as_py())
        q = str(tbl["question"][i].as_py()).strip()
        ans = str(tbl["answer"][i].as_py()).strip()
        ctx = tbl["context"][i].as_py()
        sf = tbl["supporting_facts"][i].as_py()
        titles = list(dict.fromkeys(sf["title"]))
        if len(titles) != 2 or any(t in used_titles for t in titles):
            continue
        tmap = dict(zip(ctx["title"], ctx["sentences"], strict=False))
        if not all(t in tmap for t in titles):
            continue
        doc = "\n\n".join(f"{t}: " + " ".join(tmap[t]) for t in titles)
        if not (250 <= len(doc) <= 1250):
            continue

        if mode == "comparison":
            if ans.lower() not in {"yes", "no"}:
                continue
            used_titles.update(titles)
            bool_val = ans.lower() == "yes"
            fields = {
                "primary_subject": FieldSpec(
                    name="primary_subject",
                    type=FieldType.TEXT,
                    instructions="Title of the first encyclopedia entry presented in the document.",
                ),
                "secondary_subject": FieldSpec(
                    name="secondary_subject",
                    type=FieldType.TEXT,
                    instructions="Title of the second encyclopedia entry presented in the document.",
                ),
                "comparison_result": FieldSpec(
                    name="comparison_result",
                    type=FieldType.BOOLEAN,
                    instructions=f"Answer the factual comparison strictly from the document: {q}",
                ),
                "doi_identifier": FieldSpec(
                    name="doi_identifier",
                    type=FieldType.TEXT,
                    instructions="Digital Object Identifier (DOI) if present in the document; otherwise null.",
                ),
            }
            labels = {
                "primary_subject": _label(titles[0], doc=doc, evidence=titles[0]),
                "secondary_subject": _label(titles[1], doc=doc, evidence=titles[1]),
                "comparison_result": _label(bool_val),
                "doi_identifier": _label(None, status=ValueStatus.MISSING),
            }
            fam = "hotpot_wiki_comparison"
        elif mode == "chronology":
            if not re.fullmatch(r"\d{4}", ans) or ans not in doc:
                continue
            used_titles.update(titles)
            fields = {
                "primary_subject": FieldSpec(
                    name="primary_subject",
                    type=FieldType.TEXT,
                    instructions="Title of the first encyclopedia entry in the document.",
                ),
                "target_year": FieldSpec(
                    name="target_year",
                    type=FieldType.NUMBER,
                    integer=True,
                    instructions=f"Extract the exact 4-digit year answering: {q}",
                ),
                "isbn_number": FieldSpec(
                    name="isbn_number",
                    type=FieldType.TEXT,
                    instructions="ISBN book identifier if explicitly stated; otherwise null.",
                ),
            }
            labels = {
                "primary_subject": _label(titles[0], doc=doc, evidence=titles[0]),
                "target_year": _label(int(ans), doc=doc, evidence=ans),
                "isbn_number": _label(None, status=ValueStatus.MISSING),
            }
            fam = "hotpot_wiki_chronology"
        elif mode == "entities":
            if ans.lower() in {"yes", "no"} or re.fullmatch(r"\d+", ans):
                continue
            if not (4 <= len(ans) <= 45) or ans not in doc or ans in titles:
                continue
            used_titles.update(titles)
            fields = {
                "primary_subject": FieldSpec(
                    name="primary_subject",
                    type=FieldType.TEXT,
                    instructions="Title of the first encyclopedia entry in the document.",
                ),
                "answer_entity": FieldSpec(
                    name="answer_entity",
                    type=FieldType.TEXT,
                    instructions=f"Extract the exact verbatim span answering: {q}",
                ),
                "patent_number": FieldSpec(
                    name="patent_number",
                    type=FieldType.TEXT,
                    instructions="Patent filing number if stated in the document; otherwise null.",
                ),
            }
            labels = {
                "primary_subject": _label(titles[0], doc=doc, evidence=titles[0]),
                "answer_entity": _label(ans, doc=doc, evidence=ans),
                "patent_number": _label(None, status=ValueStatus.MISSING),
            }
            fam = "hotpot_wiki_entities"
        else:
            raise ValueError(f"Unknown hotpot mode: {mode}")

        records.append(
            _make_record(
                rec_id=f"p13_nat_hotpot_{mode}_{hid}",
                source_dataset="hotpotqa/hotpot_qa",
                source_license="CC-BY-SA-4.0",
                schema_family=fam,
                document_text=doc,
                fields=fields,
                labels=labels,
                split=split,
                stratum="natural_document",
                provenance={"hotpot_id": hid, "hotpot_mode": mode, "question": q},
            )
        )
    return records


def load_natural_fiqa_finance(split: SplitName, *, limit: int = 8) -> list[CanonicalRecord]:
    """Load unmodified personal-finance prose from cached `mteb/fiqa` with unique verified figures."""
    snap_root = HF_HUB_CACHE / "datasets--mteb--fiqa/snapshots"
    corpus_path = next(snap_root.rglob("corpus.jsonl"), None)
    if corpus_path is None:
        raise FileNotFoundError(f"Cached mteb/fiqa corpus.jsonl not found under {snap_root}")

    unit_to_iso = {"day": "D", "days": "D", "week": "W", "weeks": "W", "month": "M", "months": "M", "year": "Y", "years": "Y"}
    records: list[CanonicalRecord] = []

    fields = {
        "stated_dollar_amount": FieldSpec(
            name="stated_dollar_amount",
            type=FieldType.NUMBER,
            unit="USD",
            instructions="Exact US dollar amount explicitly stated in the post (numeric value without currency symbol); null if no dollar amount is given.",
        ),
        "stated_time_period": FieldSpec(
            name="stated_time_period",
            type=FieldType.DURATION,
            instructions="Exact time period or duration explicitly mentioned in the post (ISO 8601 duration); null if none is stated.",
            constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
        ),
        "topic_area": FieldSpec(
            name="topic_area",
            type=FieldType.ENUM,
            enum=["retirement_or_tax", "loans_or_credit", "investing_or_stocks", "banking_or_other"],
            instructions="Primary personal-finance topic discussed in the post.",
        ),
        "account_routing_number": FieldSpec(
            name="account_routing_number",
            type=FieldType.TEXT,
            instructions="9-digit ABA bank routing number if explicitly stated; otherwise null.",
        ),
    }

    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if len(records) >= limit:
            break
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row["text"]).strip()
        if not (250 <= len(text) <= 950):
            continue
        dollars = re.findall(r"\$(\d[\d,]*(?:\.\d+)?)\b", text)
        durs = re.findall(r"\b(\d+)\s+(days?|weeks?|months?|years?)\b", text, re.I)
        # Require strictly 1 unique dollar amount AND 1 unique duration to guarantee zero ambiguity!
        if len(set(dollars)) != 1 or len(durs) != 1:
            continue
        if re.search(r"\b\d+[kKmMbB]\b", text):  # avoid $10k ambiguity
            continue
        amt_str = dollars[0]
        amt_val = float(amt_str.replace(",", ""))
        if amt_val.is_integer():
            amt_val = int(amt_val)
        qty, unit_raw = durs[0]
        iso_dur = f"P{qty}{unit_to_iso[unit_raw.lower()]}"

        low = text.lower()
        if any(k in low for k in ("401k", "401(k)", "ira", "roth", "irs", "tax", "social security", "pension")):
            topic = "retirement_or_tax"
        elif any(k in low for k in ("loan", "mortgage", "credit card", "debt", "apr", "borrow")):
            topic = "loans_or_credit"
        elif any(k in low for k in ("stock", "share", "dividend", "etf", "index fund", "portfolio", "market")):
            topic = "investing_or_stocks"
        else:
            continue  # keep unambiguous topic classification

        fid = str(row["_id"])
        labels = {
            "stated_dollar_amount": _label(amt_val, doc=text, evidence=f"${amt_str}", unit="USD"),
            "stated_time_period": _label(iso_dur, doc=text, evidence=f"{qty} {unit_raw}"),
            "topic_area": _label(topic),
            "account_routing_number": _label(None, status=ValueStatus.MISSING),
        }
        records.append(
            _make_record(
                rec_id=f"p13_nat_fiqa_{fid}",
                source_dataset="mteb/fiqa",
                source_license="CC-BY-SA-4.0",
                schema_family="fiqa_finance_snippets",
                document_text=text,
                fields=fields,
                labels=labels,
                split=split,
                stratum="natural_document",
                provenance={"fiqa_id": fid},
            )
        )
    return records


# ---------------------------------------------------------------------------
# Stratum 2: External Generated Benchmark (`fastino/fast-decisions`, unseen!)
# ---------------------------------------------------------------------------


def load_external_fastino_email_triage(split: SplitName, *, limit: int = 16) -> list[CanonicalRecord]:
    """Load completely unseen external benchmark `fastino/fast-decisions/email_triage.jsonl`."""
    snap_root = HF_HUB_CACHE / "datasets--fastino--fast-decisions/snapshots"
    path = next(snap_root.rglob("email_triage.jsonl"), None)
    if path is None:
        raise FileNotFoundError(f"Cached fastino/fast-decisions email_triage.jsonl not found under {snap_root}")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Deterministically stratify across categories/phishing/needs_reply
    rows_sorted = sorted(
        enumerate(rows),
        key=lambda item: hashlib.sha256(f"p13_fastino_{item[0]}".encode()).hexdigest(),
    )

    fields = {
        "sender_name": FieldSpec(
            name="sender_name",
            type=FieldType.TEXT,
            instructions="Display name of the email sender from the From header (without email address).",
        ),
        "sender_email": FieldSpec(
            name="sender_email",
            type=FieldType.TEXT,
            instructions="Exact email address of the sender inside angle brackets in the From header.",
        ),
        "email_subject": FieldSpec(
            name="email_subject",
            type=FieldType.TEXT,
            instructions="Exact Subject line of the email.",
        ),
        "category": FieldSpec(
            name="category",
            type=FieldType.ENUM,
            enum=["billing", "support", "sales", "legal", "recruiting", "calendar", "newsletter", "security"],
            instructions="Primary triage category of the email.",
        ),
        "action": FieldSpec(
            name="action",
            type=FieldType.ENUM,
            enum=["reply", "approve", "fyi", "escalate"],
            instructions="Recommended triage action for the email.",
        ),
        "needs_reply": FieldSpec(
            name="needs_reply",
            type=FieldType.BOOLEAN,
            instructions="True if the email requires a reply; false if no reply is needed.",
        ),
        "is_phishing": FieldSpec(
            name="is_phishing",
            type=FieldType.BOOLEAN,
            instructions="True if the email is a phishing or fraudulent security attempt; false if legitimate.",
        ),
    }

    records: list[CanonicalRecord] = []
    for idx, row in rows_sorted:
        if len(records) >= limit:
            break
        text = str(row["input"]).strip()
        m_from = re.search(r"^From:\s*(.+?)\s*<([^>\s]+)>\s*$", text, re.M)
        m_subj = re.search(r"^Subject:\s*(.+?)\s*$", text, re.M)
        if not m_from or not m_subj:
            continue
        cls_map = {c["task"]: c["true_label"][0] for c in row["output"]["classifications"]}
        if not {"category", "action", "needs_reply", "is_phishing"}.issubset(cls_map):
            continue
        sender_name = m_from.group(1).strip().strip('"')
        sender_email = m_from.group(2).strip()
        subject = m_subj.group(1).strip()

        labels = {
            "sender_name": _label(sender_name, doc=text, evidence=sender_name),
            "sender_email": _label(sender_email, doc=text, evidence=sender_email),
            "email_subject": _label(subject, doc=text, evidence=subject),
            "category": _label(cls_map["category"]),
            "action": _label(cls_map["action"]),
            "needs_reply": _label(cls_map["needs_reply"] == "yes"),
            "is_phishing": _label(cls_map["is_phishing"] == "yes"),
        }
        records.append(
            _make_record(
                rec_id=f"p13_ext_fastino_email_{idx:03d}",
                source_dataset="fastino/fast-decisions",
                source_license="Apache-2.0",
                schema_family="fastino_email_triage",
                document_text=text,
                fields=fields,
                labels=labels,
                split=split,
                stratum="external_generated",
                provenance={"upstream_row_index": idx, "upstream_file": "email_triage.jsonl"},
            )
        )
    return records


# ---------------------------------------------------------------------------
# Stratum 3: Authored Structurally Distinct Multi-Family Domains
# ---------------------------------------------------------------------------


def _build_boolean_cf_family(
    *,
    prefix: str,
    schema_family: str,
    split: SplitName,
    domain_kind: str,
) -> list[CanonicalRecord]:
    """Build 8-doc (4 complete counterfactual pairs) Boolean + C5 domain family.

    Each domain has its own distinct document layout, languages, and schema while
    testing affirmative (`true`), explicit negation (`false`), genuine absence (`missing`),
    and distractor negation statements across paired edits!
    """
    records: list[CanonicalRecord] = []

    if domain_kind == "aviation_ad":
        # Search family 1: Aviation Airworthiness Directive (EN/DE/FR, 4 CF pairs = 8 docs)
        specs = {
            "directive_id": FieldSpec(name="directive_id", type=FieldType.TEXT, instructions="Airworthiness directive identifier."),
            "effective_date": FieldSpec(name="effective_date", type=FieldType.DATE, instructions="Date the directive takes effect (YYYY-MM-DD)."),
            "compliance_hours": FieldSpec(name="compliance_hours", type=FieldType.NUMBER, integer=True, unit="hours", instructions="Maximum flight hours permitted before inspection."),
            "grounding_required": FieldSpec(name="grounding_required", type=FieldType.BOOLEAN, instructions="Whether immediate aircraft grounding prior to next flight is mandated. True if required, false if explicitly not required, null if unstated."),
            "severity": FieldSpec(name="severity", type=FieldType.ENUM, enum=["emergency", "mandatory", "advisory"], instructions="Regulatory severity classification."),
            "affected_models": FieldSpec(name="affected_models", type=FieldType.LIST, items="text", instructions="List of aircraft models explicitly subject to this directive."),
        }
        cases = [
            ("ad1", "en", "AD-2026-114", "14/05/2026", "2026-05-14", 250, "emergency", ["A321neo", "A320neo"],
             "Immediate grounding prior to next flight is mandatory for all affected airframes.", True,
             "Immediate grounding prior to next flight is NOT required; operators may continue revenue service until the hour limit.", False),
            ("ad2", "de", "LTA-2026-089", "03.07.2026", "2026-07-03", 120, "mandatory", ["Dornier 328", "ATR 72-600"],
             "Ein sofortiges Flugverbot vor dem nächsten Start ist ausdrücklich nicht erforderlich.", False,
             "Ein sofortiges Flugverbot vor dem nächsten Start ist zwingend vorgeschrieben.", True),
            ("ad3", "fr", "CN-2026-205", "19/08/2026", "2026-08-19", 400, "advisory", ["Falcon 8X"],
             "L'immobilisation immédiate au sol avant le prochain vol n'est pas exigée pour cette révision.", False,
             "Les instructions opérationnelles de roulage restent inchangées; aucune décision d'immobilisation n'est mentionnée dans ce bulletin.", None),
            ("ad4", "en", "AD-2026-312", "2026-09-22", "2026-09-22", 75, "emergency", ["B737-8", "B737-9"],
             "Note: Auxiliary cabin lighting waivers are not affected. Immediate grounding prior to next flight is required for all listed serials.", True,
             "Note: Auxiliary cabin lighting waivers are not affected. Immediate grounding prior to next flight is explicitly waived and not required.", False),
        ]
        for idx, (gid, lang, did, d_raw, d_iso, hrs, sev, models, base_clause, base_bool, edit_clause, edit_bool) in enumerate(cases):
            for role, clause, bval in (("base", base_clause, base_bool), ("edit", edit_clause, edit_bool)):
                doc = (
                    f"CIVIL AVIATION SAFETY BULLETIN // {did}\n"
                    f"Classification: {sev} | Effective: {d_raw}\n"
                    f"Applicable Fleet: {', '.join(models)}\n"
                    f"Compliance Window: Within {hrs} flight hours.\n"
                    f"Operational Ruling: {clause}\n"
                    f"Distractor Notice: Prior superseded bulletin AD-2024-001 was rescinded last year."
                )
                labels = {
                    "directive_id": _label(did, doc=doc, evidence=did),
                    "effective_date": _label(d_iso, doc=doc, evidence=d_raw),
                    "compliance_hours": _label(hrs, doc=doc, evidence=str(hrs), unit="hours"),
                    "grounding_required": (
                        _label(bval) if bval is not None else _label(None, status=ValueStatus.MISSING)
                    ),
                    "severity": _label(sev, doc=doc, evidence=sev),
                    "affected_models": _label(models, doc=doc, evidence=models),
                }
                records.append(
                    _make_record(
                        rec_id=f"{prefix}_{gid}_{role}",
                        source_dataset="clairlet/p13-authored",
                        source_license="Apache-2.0",
                        schema_family=schema_family,
                        document_text=doc,
                        fields=specs,
                        labels=labels,
                        split=split,
                        stratum="authored_fixture",
                        language=lang,
                        provenance={"cf_group": f"{prefix}_{gid}", "cf_role": role, "cf_changed_keys": ["grounding_required"]},
                    )
                )

    elif domain_kind == "biolab_reagent":
        # Search family 2: Biolab Reagent Assay (EN/ES/IT, Boolean CF + decimal duration + explicit-pattern list)
        specs = {
            "assay_code": FieldSpec(name="assay_code", type=FieldType.TEXT, instructions="Laboratory assay batch identifier."),
            "incubation_duration": FieldSpec(
                name="incubation_duration",
                type=FieldType.DURATION,
                instructions="Exact incubation duration in ISO 8601 format.",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Incubation:", "Incubación:", "Incubazione:"]}}},
            ),
            "requires_biosafety_hood": FieldSpec(name="requires_biosafety_hood", type=FieldType.BOOLEAN, instructions="Whether a certified Class II biosafety hood is required. True if required, false if explicitly not required, null if not addressed."),
            "reagent_lot_codes": FieldSpec(
                name="reagent_lot_codes",
                type=FieldType.LIST,
                items="text",
                instructions="All valid reagent lot codes matching RG-[A-Z]{2}-[0-9]{4} (case-sensitive, excluding extended suffix codes) in source order.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"RG-[A-Z]{2}-[0-9]{4}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "forbid_following": r"-[0-9A-Za-z]",
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "null",
                    }
                },
            ),
            "storage_temp_c": FieldSpec(name="storage_temp_c", type=FieldType.NUMBER, unit="C", instructions="Target storage temperature in degrees Celsius."),
        }
        cases = [
            ("bio1", "en", "ASSAY-410", "Incubation: 1.5 hours at 37 C.", "PT1.5H", "1.5 hours", -20,
             "Lots dispensed: RG-AB-1042, rg-ab-9999 (lowercase invalid), RG-CD-2048-X (extended invalid), RG-AB-1042.",
             ["RG-AB-1042", "RG-AB-1042"],
             "Class II biosafety hood is strictly required during pipetting.", True,
             "Class II biosafety hood is not required; standard open-bench handling is cleared.", False),
            ("bio2", "es", "ENSAYO-512", "Incubación: 45 minutos en agitador.", "PT45M", "45 minutos", 4,
             "Lotes validados: RG-MX-3310 y RG-PQ-4421 (ignorar RG-MX-3310-9).",
             ["RG-MX-3310", "RG-PQ-4421"],
             "No se requiere cabina de bioseguridad clase II para este reactivo no patógeno.", False,
             "Se requiere cabina de bioseguridad clase II obligatoriamente.", True),
            ("bio3", "it", "SAGGIO-619", "Incubazione: 2,5 ore a temperatura ambiente.", "PT2.5H", "2,5 ore", -80,
             "Nessun lotto reagente RG applicabile in questo controllo negativo.",
             None,
             "La cappa di biosicurezza di classe II non è necessaria.", False,
             "Il protocollo non specifica alcun requisito relativo alla cappa di biosicurezza.", None),
            ("bio4", "en", "ASSAY-725", "Incubation: 0 hours (immediate photometric read).", "PT0S", "0 hours", 2,
             "Active lots: RG-ZZ-8801; distractor RG-Z-8801 and RG-ZZ-88011.",
             ["RG-ZZ-8801"],
             "Distractor: Fume extractor not needed for water blank. Class II biosafety hood is required for sample prep.", True,
             "Distractor: Fume extractor not needed for water blank. Class II biosafety hood is explicitly NOT required for sample prep.", False),
        ]
        for gid, lang, acode, inc_line, iso_d, ev_d, temp, lot_line, lots, base_c, base_b, edit_c, edit_b in cases:
            for role, clause, bval in (("base", base_c, base_b), ("edit", edit_c, edit_b)):
                doc = (
                    f"BIOCHEMISTRY ASSAY SHEET [{acode}]\n"
                    f"Storage Temperature: {temp} C\n"
                    f"{inc_line}\n"
                    f"Safety Control: {clause}\n"
                    f"{lot_line}\n"
                    f"Note: Calibration check interval is 30 days."
                )
                labels = {
                    "assay_code": _label(acode, doc=doc, evidence=acode),
                    "incubation_duration": _label(iso_d, doc=doc, evidence=ev_d),
                    "requires_biosafety_hood": _label(bval) if bval is not None else _label(None, status=ValueStatus.MISSING),
                    "reagent_lot_codes": _label(lots, doc=doc, evidence=lots) if lots is not None else _label(None, status=ValueStatus.MISSING),
                    "storage_temp_c": _label(temp, doc=doc, evidence=str(temp), unit="C"),
                }
                records.append(
                    _make_record(
                        rec_id=f"{prefix}_{gid}_{role}",
                        source_dataset="clairlet/p13-authored",
                        source_license="Apache-2.0",
                        schema_family=schema_family,
                        document_text=doc,
                        fields=specs,
                        labels=labels,
                        split=split,
                        stratum="authored_fixture",
                        language=lang,
                        provenance={"cf_group": f"{prefix}_{gid}", "cf_role": role, "cf_changed_keys": ["requires_biosafety_hood"]},
                    )
                )

    elif domain_kind == "hazmat_maritime":
        # Confirmation family: Maritime Hazmat Manifest (EN/DE, 4 CF pairs = 8 docs)
        specs = {
            "vessel_name": FieldSpec(name="vessel_name", type=FieldType.TEXT, instructions="Name of the cargo vessel."),
            "departure_date": FieldSpec(name="departure_date", type=FieldType.DATE, instructions="Scheduled vessel departure date (YYYY-MM-DD)."),
            "departure_time": FieldSpec(name="departure_time", type=FieldType.TIME, instructions="Scheduled local departure time (HH:MM)."),
            "gross_tonnage": FieldSpec(name="gross_tonnage", type=FieldType.NUMBER, integer=True, unit="MT", instructions="Total declared cargo weight in metric tons."),
            "contains_flammable_cargo": FieldSpec(name="contains_flammable_cargo", type=FieldType.BOOLEAN, instructions="True if Class 3 flammable cargo is declared aboard; false if explicitly declared absent/no flammable cargo; null if not mentioned."),
            "port_clearance": FieldSpec(name="port_clearance", type=FieldType.ENUM, enum=["cleared", "hold", "inspection_pending"], instructions="Current port authority clearance status."),
        }
        cases = [
            ("hm1", "en", "MV Nordic Star", "18/06/2026", "2026-06-18", 14200, "cleared",
             "Hazmat Declaration: Class 3 flammable liquids are loaded in Hold 2.", True,
             "Hazmat Declaration: No Class 3 flammable cargo is carried aboard this voyage.", False),
            ("hm2", "de", "MS Elbe Trader", "29.08.2026", "2026-08-29", 8750, "inspection_pending",
             "Gefahrguterklärung: Keine brennbaren Güter der Klasse 3 an Bord.", False,
             "Gefahrguterklärung: Brennbare Flüssigkeiten der Klasse 3 sind in Luke 4 verladen.", True),
            ("hm3", "en", "MV Baltic Crest", "05/10/2026", "2026-10-05", 22100, "hold",
             "Hazmat Declaration: Vessel carries zero Class 3 flammable materials; dry bulk grain only.", False,
             "Cargo Remarks: Ballast inspection completed at berth 9; flammable status not documented in this summary.", None),
            ("hm4", "de", "MS Nordsee Wind", "11.11.2026", "2026-11-11", 6340, "cleared",
             "Hinweis: Kühlcontainer sind ausgeschaltet. Gefahrguterklärung: Brennbare Klasse-3-Ladung befindet sich im Vorderdeck.", True,
             "Hinweis: Kühlcontainer sind ausgeschaltet. Gefahrguterklärung: Es befindet sich keinerlei brennbare Klasse-3-Ladung an Bord.", False),
        ]
        for gid, lang, vessel, d_raw, d_iso, tons, status_enum, base_c, base_b, edit_c, edit_b in cases:
            for role, clause, bval in (("base", base_c, base_b), ("edit", edit_c, edit_b)):
                doc = (
                    f"PORT HARBOR MASTER MANIFEST\n"
                    f"Vessel: {vessel} | Departure: {d_raw} at 06:30\n"
                    f"Declared Weight: {tons} MT | Clearance Status: {status_enum}\n"
                    f"{clause}\n"
                    f"Berth Fee Receipt: Paid in full."
                )
                labels = {
                    "vessel_name": _label(vessel, doc=doc, evidence=vessel),
                    "departure_date": _label(d_iso, doc=doc, evidence=d_raw),
                    "departure_time": _label("06:30", doc=doc, evidence="06:30"),
                    "gross_tonnage": _label(tons, doc=doc, evidence=str(tons), unit="MT"),
                    "contains_flammable_cargo": _label(bval) if bval is not None else _label(None, status=ValueStatus.MISSING),
                    "port_clearance": _label(status_enum, doc=doc, evidence=status_enum),
                }
                records.append(
                    _make_record(
                        rec_id=f"{prefix}_{gid}_{role}",
                        source_dataset="clairlet/p13-authored",
                        source_license="Apache-2.0",
                        schema_family=schema_family,
                        document_text=doc,
                        fields=specs,
                        labels=labels,
                        split=split,
                        stratum="authored_fixture",
                        language=lang,
                        provenance={"cf_group": f"{prefix}_{gid}", "cf_role": role, "cf_changed_keys": ["contains_flammable_cargo"]},
                    )
                )

    elif domain_kind == "customs_tariff":
        # Confirmation family: Customs Tariff Ruling (EN/FR, 4 CF pairs = 8 docs, nested object + Boolean CF)
        specs = {
            "ruling_reference": FieldSpec(name="ruling_reference", type=FieldType.TEXT, instructions="Customs binding tariff ruling reference number."),
            "issue_date": FieldSpec(name="issue_date", type=FieldType.DATE, instructions="Date the ruling was issued (YYYY-MM-DD)."),
            "ad_valorem_rate_pct": FieldSpec(name="ad_valorem_rate_pct", type=FieldType.NUMBER, unit="%", instructions="Applicable ad valorem duty rate percentage."),
            "preferential_origin_eligible": FieldSpec(name="preferential_origin_eligible", type=FieldType.BOOLEAN, instructions="True if goods qualify for preferential tariff origin; false if explicitly disqualified/not eligible; null if undetermined."),
            "commodity_profile": FieldSpec(
                name="commodity_profile",
                type=FieldType.OBJECT,
                instructions="Commodity HS heading and country of manufacture.",
                properties={
                    "hs_code": FieldSpec(name="hs_code", type=FieldType.TEXT, instructions="6-digit or 8-digit HS tariff code."),
                    "origin_country": FieldSpec(name="origin_country", type=FieldType.TEXT, instructions="Declared country of manufacture."),
                },
            ),
        }
        cases = [
            ("ct1", "en", "BTI-EU-90211", "22/04/2026", "2026-04-22", 4.5, "8504.40", "Vietnam",
             "Origin Ruling: Goods satisfy preferential trade agreement rules and are eligible for preferential origin.", True,
             "Origin Ruling: Goods fail regional value content rules and are NOT eligible for preferential origin.", False),
            ("ct2", "fr", "RTC-FR-44810", "09/06/2026", "2026-06-09", 6.2, "7308.90", "Morocco",
             "Origine préférentielle : La marchandise n'est pas éligible au régime préférentiel.", False,
             "Origine préférentielle : La marchandise est pleinement éligible au tarif préférentiel.", True),
            ("ct3", "en", "BTI-UK-77412", "14/09/2026", "2026-09-14", 0.0, "3004.90", "Switzerland",
             "Origin Ruling: Explicitly disqualified from preferential origin due to third-country transshipment.", False,
             "Origin Ruling: Importer did not submit an origin certificate; preferential eligibility was not assessed in this notice.", None),
            ("ct4", "fr", "RTC-BE-55190", "2026-10-03", "2026-10-03", 12.0, "6110.20", "Portugal",
             "Note : L'exonération TVA n'est pas traitée ici. Origine préférentielle : Éligible au régime préférentiel EUR.1.", True,
             "Note : L'exonération TVA n'est pas traitée ici. Origine préférentielle : Non éligible au régime préférentiel EUR.1.", False),
        ]
        for gid, lang, ref, d_raw, d_iso, rate, hs, country, base_c, base_b, edit_c, edit_b in cases:
            for role, clause, bval in (("base", base_c, base_b), ("edit", edit_c, edit_b)):
                doc = (
                    f"BINDING TARIFF INFORMATION // {ref}\n"
                    f"Issued: {d_raw} | Duty Rate: {rate}%\n"
                    f"Commodity Table:\n"
                    f"| HS Code | Manufacture Country |\n"
                    f"| {hs} | {country} |\n"
                    f"{clause}"
                )
                labels = {
                    "ruling_reference": _label(ref, doc=doc, evidence=ref),
                    "issue_date": _label(d_iso, doc=doc, evidence=d_raw),
                    "ad_valorem_rate_pct": _label(rate, doc=doc, evidence=str(rate), unit="%"),
                    "preferential_origin_eligible": _label(bval) if bval is not None else _label(None, status=ValueStatus.MISSING),
                    "commodity_profile": _label({"hs_code": hs, "origin_country": country}),
                }
                records.append(
                    _make_record(
                        rec_id=f"{prefix}_{gid}_{role}",
                        source_dataset="clairlet/p13-authored",
                        source_license="Apache-2.0",
                        schema_family=schema_family,
                        document_text=doc,
                        fields=specs,
                        labels=labels,
                        split=split,
                        stratum="authored_fixture",
                        language=lang,
                        provenance={"cf_group": f"{prefix}_{gid}", "cf_role": role, "cf_changed_keys": ["preferential_origin_eligible"]},
                    )
                )

    elif domain_kind == "insurance_subrogation":
        # Confirmation family: Insurance Subrogation Claim (EN/ZH, 4 CF pairs = 8 docs)
        specs = {
            "claim_number": FieldSpec(name="claim_number", type=FieldType.TEXT, instructions="Insurance subrogation claim identifier."),
            "loss_date": FieldSpec(name="loss_date", type=FieldType.DATE, instructions="Date the insured loss occurred (YYYY-MM-DD)."),
            "claimed_recovery_usd": FieldSpec(name="claimed_recovery_usd", type=FieldType.NUMBER, unit="USD", instructions="Recovery amount demanded in USD."),
            "subrogation_waived": FieldSpec(name="subrogation_waived", type=FieldType.BOOLEAN, instructions="True if the insurer explicitly waived subrogation rights; false if subrogation is NOT waived/preserved; null if unstated."),
            "liability_status": FieldSpec(name="liability_status", type=FieldType.ENUM, enum=["accepted", "disputed", "pending_review"], instructions="Third-party liability status."),
        }
        cases = [
            ("is1", "en", "SUB-2026-0411", "08/03/2026", "2026-03-08", 48250.5, "accepted",
             "Endorsement Review: Subrogation rights were explicitly waived under Clause 19B.", True,
             "Endorsement Review: Subrogation rights were NOT waived; full recovery action remains preserved.", False),
            ("is2", "zh", "SUB-2026-0529", "2026年5月17日", "2026-05-17", 19800, "disputed",
             "条款审核：保险人未放弃代位求偿权，保留全部追偿权利。", False,
             "条款审核：保险人已明确放弃代位求偿权。", True),
            ("is3", "en", "SUB-2026-0633", "2026-07-12", "2026-07-12", 125000, "pending_review",
             "Endorsement Review: No waiver of subrogation exists on this policy.", False,
             "Endorsement Review: Policy endorsement archive is currently unavailable; waiver status not recorded here.", None),
            ("is4", "zh", "SUB-2026-0740", "2026年9月4日", "2026-09-04", 7340, "accepted",
             "备注：免赔额不予退还。条款审核：本保单已明确放弃代位求偿权。", True,
             "备注：免赔额不予退还。条款审核：本保单绝对未放弃代位求偿权。", False),
        ]
        for gid, lang, cnum, d_raw, d_iso, amt, liab, base_c, base_b, edit_c, edit_b in cases:
            for role, clause, bval in (("base", base_c, base_b), ("edit", edit_c, edit_b)):
                doc = (
                    f"SUBROGATION DEMAND FILE — {cnum}\n"
                    f"Date of Loss: {d_raw} | Recovery Demand: USD {amt}\n"
                    f"Third-Party Liability: {liab}\n"
                    f"{clause}"
                )
                labels = {
                    "claim_number": _label(cnum, doc=doc, evidence=cnum),
                    "loss_date": _label(d_iso, doc=doc, evidence=d_raw),
                    "claimed_recovery_usd": _label(amt, doc=doc, evidence=str(amt), unit="USD"),
                    "subrogation_waived": _label(bval) if bval is not None else _label(None, status=ValueStatus.MISSING),
                    "liability_status": _label(liab, doc=doc, evidence=liab),
                }
                records.append(
                    _make_record(
                        rec_id=f"{prefix}_{gid}_{role}",
                        source_dataset="clairlet/p13-authored",
                        source_license="Apache-2.0",
                        schema_family=schema_family,
                        document_text=doc,
                        fields=specs,
                        labels=labels,
                        split=split,
                        stratum="authored_fixture",
                        language=lang,
                        provenance={"cf_group": f"{prefix}_{gid}", "cf_role": role, "cf_changed_keys": ["subrogation_waived"]},
                    )
                )

    elif domain_kind == "maritime_charter_cal":
        # Calibration CF family: Maritime Charter Party (EN/DE/NL, 4 CF pairs = 8 docs)
        specs = {
            "charter_code": FieldSpec(name="charter_code", type=FieldType.TEXT, instructions="Charter party reference number."),
            "laycan_start": FieldSpec(name="laycan_start", type=FieldType.DATE, instructions="Start date of laycan window (YYYY-MM-DD)."),
            "demurrage_rate_usd": FieldSpec(name="demurrage_rate_usd", type=FieldType.NUMBER, unit="USD", instructions="Daily demurrage rate in USD."),
            "laytime_duration": FieldSpec(
                name="laytime_duration",
                type=FieldType.DURATION,
                instructions="Allowed laytime duration (ISO 8601).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Allowed Laytime:", "Liegezeit:", "Ligtijd:"]}}},
            ),
            "ice_clause_active": FieldSpec(name="ice_clause_active", type=FieldType.BOOLEAN, instructions="True if the Baltic ice clause applies; false if excluded; null if unstated."),
        }
        cases = [
            ("mc1", "en", "CP-2026-101", "12/04/2026", "2026-04-12", 18500, "Allowed Laytime: 72 hours.", "PT72H", "72 hours",
             "Ice Clause: Baltic ice clause is active and incorporated.", True,
             "Ice Clause: Baltic ice clause is explicitly deleted and does not apply.", False),
            ("mc2", "de", "CP-2026-202", "20.06.2026", "2026-06-20", 22000, "Liegezeit: 4 Tage.", "P4D", "4 Tage",
             "Eisklausel: Die Eisklausel findet ausdrücklich keine Anwendung.", False,
             "Eisklausel: Die Eisklausel gilt uneingeschränkt.", True),
            ("mc3", "nl", "CP-2026-303", "15-08-2026", "2026-08-15", 15000, "Ligtijd: 36 uur.", "PT36H", "36 uur",
             "IJsclausule: Niet van toepassing op deze zomercyclus.", False,
             "Opmerking: Havenloodsen voor rekening van bevrachter.", None),
            ("mc4", "en", "CP-2026-404", "2026-11-01", "2026-11-01", 27500, "Allowed Laytime: 5 days.", "P5D", "5 days",
             "Ice Clause: Active for all ports north of 59N.", True,
             "Ice Clause: Expressly excluded for this fixture.", False),
        ]
        for gid, lang, code, d_raw, d_iso, rate, lay_line, iso_d, ev_d, base_c, base_b, edit_c, edit_b in cases:
            for role, clause, bval in (("base", base_c, base_b), ("edit", edit_c, edit_b)):
                doc = (
                    f"VOYAGE CHARTER RECAP {code}\n"
                    f"Laycan Commences: {d_raw} | Demurrage: USD {rate}/day\n"
                    f"{lay_line}\n"
                    f"{clause}\n"
                    f"Distractor: Charterer notice period is 14 days."
                )
                labels = {
                    "charter_code": _label(code, doc=doc, evidence=code),
                    "laycan_start": _label(d_iso, doc=doc, evidence=d_raw),
                    "demurrage_rate_usd": _label(rate, doc=doc, evidence=str(rate), unit="USD"),
                    "laytime_duration": _label(iso_d, doc=doc, evidence=ev_d),
                    "ice_clause_active": _label(bval) if bval is not None else _label(None, status=ValueStatus.MISSING),
                }
                records.append(
                    _make_record(
                        rec_id=f"{prefix}_{gid}_{role}",
                        source_dataset="clairlet/p13-authored",
                        source_license="Apache-2.0",
                        schema_family=schema_family,
                        document_text=doc,
                        fields=specs,
                        labels=labels,
                        split=split,
                        stratum="authored_fixture",
                        language=lang,
                        provenance={"cf_group": f"{prefix}_{gid}", "cf_role": role, "cf_changed_keys": ["ice_clause_active"]},
                    )
                )
    else:
        raise ValueError(f"Unknown boolean CF domain: {domain_kind}")

    return records


def _build_explicit_pattern_list_families(split_name: str) -> list[CanonicalRecord]:
    """Build prospective explicit-pattern list families (+ separate semantic lists!).

    Covers: exact identifiers, similar-but-invalid near-misses, 4-part version extensions,
    embedded punctuation, repeated values (preserve vs deduplicate), Unicode boundaries,
    case sensitivity, empty docs & zero matches (`null` vs `empty_list`), distractor rows,
    scoped table/section extraction, ordered vs unordered (`ordered=False`), nested object
    lists with item association, and long lists (> 12 items).
    """
    records: list[CanonicalRecord] = []
    split = SplitName.CALIBRATION if split_name == "calibration" else SplitName.VALIDATION

    if split_name == "search":
        # 1. Firmware Release Bulletin (version strings w/ 4-part extensions, case-sensitive IDs, zero matches, long lists)
        specs = {
            "bulletin_id": FieldSpec(name="bulletin_id", type=FieldType.TEXT, instructions="Firmware bulletin reference."),
            "release_date": FieldSpec(name="release_date", type=FieldType.DATE, instructions="Release date (YYYY-MM-DD)."),
            "semver_releases": FieldSpec(
                name="semver_releases",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact 3-part semantic versions matching v[0-9]+.[0-9]+.[0-9]+ (excluding 4-part versions like v1.2.3.4) in source order, preserving repeats.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"v[0-9]+\.[0-9]+\.[0-9]+",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "forbid_following": r"\.[0-9]",
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "null",
                    }
                },
            ),
            "patch_tickets": FieldSpec(
                name="patch_tickets",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact case-sensitive patch tickets matching FW-[A-Z]{2}[0-9]{4} in source order; return empty list if none.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"FW-[A-Z]{2}[0-9]{4}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "empty_list",
                    }
                },
            ),
            "channel": FieldSpec(name="channel", type=FieldType.ENUM, enum=["stable", "lts", "beta"], instructions="Release channel."),
        }
        items = [
            ("fb1", "en", "FWB-2026-01", "2026-02-14", "stable",
             "Upgrades v2.4.1 -> v2.4.2 (skip hotfix v2.4.1.9 and uppercase V2.4.2). Verified v2.4.2 twice. Tickets: FW-AB1024, fw-ab9999, FW-CD2048.",
             ["v2.4.1", "v2.4.2", "v2.4.2"], ["FW-AB1024", "FW-CD2048"]),
            ("fb2", "pl", "FWB-2026-02", "2026-03-09", "lts",
             "Wydanie bez zmian wersji (odrzucono v3.0.1.0 i v3.0.1.2). Brak zgłoszeń FW dla tego pakietu.",
             None, []),
            ("fb3", "zh", "FWB-2026-03", "2026-04-21", "beta",
             "包含版本：v1.0.0、v1.1.0（不含v1.1.0.4）。修复单：FW-XY0001，FW-XY0002，FW-XY0003，FW-XY0004，FW-XY0005，FW-XY0006，FW-XY0007，FW-XY0008，FW-XY0009，FW-XY0010，FW-XY0011，FW-XY0012，FW-XY0013。",
             ["v1.0.0", "v1.1.0"], [f"FW-XY{i:04d}" for i in range(1, 14)]),
            ("fb4", "en", "FWB-2026-04", "2026-05-18", "stable",
             "Rollout: (v4.12.0), [v4.12.1]; legacy v4.12.0.1 ignored. Tickets: FW-MN3301, FW-MN3301 (reopened), FW-MN33010 (invalid 5 digits).",
             ["v4.12.0", "v4.12.1"], ["FW-MN3301", "FW-MN3301"]),
            ("fb5", "en", "FWB-2026-05", "2026-06-02", "lts",
             "Security maintenance release v5.0.0 with embedded punctuation 'v5.0.1', v5.0.2! and bad v5.0.2.7. Ticket: FW-QR7711.",
             ["v5.0.0", "v5.0.1", "v5.0.2"], ["FW-QR7711"]),
            ("fb6", "pl", "FWB-2026-06", "2026-07-11", "stable",
             "Zatwierdzono v6.1.3 oraz v6.1.4; pominięto testowe v6.1.4.2. Zgłoszenia: FW-PL4010, FW-PL4012.",
             ["v6.1.3", "v6.1.4"], ["FW-PL4010", "FW-PL4012"]),
        ]
        for rid, lang, bid, d_iso, chan, body, vers, tks in items:
            doc = f"FIRMWARE RELEASE BULLETIN {bid}\nChannel: {chan} | Date: {d_iso}\nDetails: {body}"
            labels = {
                "bulletin_id": _label(bid, doc=doc, evidence=bid),
                "release_date": _label(d_iso, doc=doc, evidence=d_iso),
                "semver_releases": _label(vers, doc=doc, evidence=vers) if vers is not None else _label(None, status=ValueStatus.MISSING),
                "patch_tickets": _label(tks, doc=doc, evidence=tks),
                "channel": _label(chan, doc=doc, evidence=chan),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_search_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="firmware_release_bulletin",
                    document_text=doc,
                    fields=specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

    elif split_name == "calibration":
        # Calibration explicit-pattern list families: pharmacy_dispensing_log + factory_calibration_certificate
        p_specs = {
            "pharmacy_branch": FieldSpec(name="pharmacy_branch", type=FieldType.TEXT, instructions="Dispensing pharmacy branch name."),
            "audit_date": FieldSpec(name="audit_date", type=FieldType.DATE, instructions="Dispensing audit date (YYYY-MM-DD)."),
            "dispensed_ndc_codes": FieldSpec(
                name="dispensed_ndc_codes",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All valid NDC codes matching [0-9]{4}-[0-9]{4}-[0-9]{2} inside the Dispensed Items section, preserving duplicates.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"[0-9]{4}-[0-9]{4}-[0-9]{2}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "scope": {"type": "section_header", "start_header": "Dispensed Items:", "stop_headers": ["Returned Items:", "Notes:"]},
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "null",
                    }
                },
            ),
            "course_duration": FieldSpec(
                name="course_duration",
                type=FieldType.DURATION,
                instructions="Prescribed medication course duration in ISO 8601 format.",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Course:", "Duración:", "Durée:"]}}},
            ),
            "cold_chain_verified": FieldSpec(name="cold_chain_verified", type=FieldType.BOOLEAN, instructions="True if cold chain was verified intact; false if explicitly broken/not verified; null if unstated."),
        }
        p_cases = [
            ("ph1", "en", "Northgate Rx", "15/03/2026", "2026-03-15", "Course: 14 days.", "P14D", "14 days",
             "Dispensed Items:\n- 0123-4567-89 (2 boxes)\n- 0123-4567-89 (refill)\n- 9876-5432-10\nReturned Items:\n- 5555-6666-77\nCold Chain: Verified intact at 4 C.",
             ["0123-4567-89", "0123-4567-89", "9876-5432-10"], True),
            ("ph2", "es", "Farmacia Sol", "21/04/2026", "2026-04-21", "Duración: 3 semanas.", "P3W", "3 semanas",
             "Dispensed Items:\n- 1111-2222-33\n- invalid 111-2222-33\nNotes:\n- Reference sample 9999-8888-77 not dispensed.\nCadena de frío: No verificada, ruptura térmica confirmada.",
             ["1111-2222-33"], False),
            ("ph3", "fr", "Pharmacie du Parc", "02/05/2026", "2026-05-02", "Durée: 10 jours.", "P10D", "10 jours",
             "Dispensed Items:\nNone issued.\nReturned Items:\n- 4444-5555-66\nChaîne du froid : Non mentionnée dans ce rapport.",
             None, None),
            ("ph4", "en", "Harbor Clinic Rx", "2026-06-19", "2026-06-19", "Course: 5 days.", "P5D", "5 days",
             "Dispensed Items:\n- 2468-1357-01, 2468-1357-02, 2468-1357-03\nNotes:\n- Audit sample 0000-0000-00.\nCold Chain: Verified intact.",
             ["2468-1357-01", "2468-1357-02", "2468-1357-03"], True),
            ("ph5", "es", "Farmacia Norte", "08/07/2026", "2026-07-08", "Duración: 28 días.", "P28D", "28 días",
             "Dispensed Items:\n- 3030-4040-50 y 3030-4040-51\nReturned Items:\n- 7070-8080-90\nCadena de frío: Verificada correctamente.",
             ["3030-4040-50", "3030-4040-51"], True),
            ("ph6", "fr", "Pharmacie Centrale", "17/08/2026", "2026-08-17", "Durée: 7 jours.", "P7D", "7 jours",
             "Dispensed Items:\n- 6123-7456-89\nNotes:\n- Ignorer 6123-7456-00.\nChaîne du froid : Non vérifiée (capteur défectueux).",
             ["6123-7456-89"], False),
        ]
        for rid, lang, branch, d_raw, d_iso, dur_line, iso_d, ev_d, body, ndcs, cold in p_cases:
            doc = f"PHARMACY DISPENSING LOG\nBranch: {branch} | Date: {d_raw}\n{dur_line}\n{body}"
            labels = {
                "pharmacy_branch": _label(branch, doc=doc, evidence=branch),
                "audit_date": _label(d_iso, doc=doc, evidence=d_raw),
                "dispensed_ndc_codes": _label(ndcs, doc=doc, evidence=ndcs) if ndcs is not None else _label(None, status=ValueStatus.MISSING),
                "course_duration": _label(iso_d, doc=doc, evidence=ev_d),
                "cold_chain_verified": _label(cold) if cold is not None else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_cal_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="pharmacy_dispensing_log",
                    document_text=doc,
                    fields=p_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # Calibration family 2: factory_calibration_certificate (scoped table column)
        f_specs = {
            "lab_name": FieldSpec(name="lab_name", type=FieldType.TEXT, instructions="Calibration laboratory name."),
            "certificate_date": FieldSpec(name="certificate_date", type=FieldType.DATE, instructions="Certificate issue date (YYYY-MM-DD)."),
            "passed_instrument_serials": FieldSpec(
                name="passed_instrument_serials",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="Instrument serial numbers matching CAL-[0-9]{5} from table rows where Status is PASS.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"CAL-[0-9]{5}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "scope": {"type": "table_column", "header": "Serial", "filter_column": "Status", "filter_equals": "PASS"},
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "empty_list",
                    }
                },
            ),
            "tolerance_ppm": FieldSpec(name="tolerance_ppm", type=FieldType.NUMBER, unit="ppm", instructions="Allowed drift tolerance in ppm."),
        }
        f_cases = [
            ("fc1", "en", "MetroLab GmbH", "12/02/2026", "2026-02-12", 5.0,
             "| Serial | Status | Note |\n| CAL-10001 | PASS | OK |\n| CAL-10002 | FAIL | Drift |\n| CAL-10003 | PASS | OK |",
             ["CAL-10001", "CAL-10003"]),
            ("fc2", "de", "Prüfzentrum Süd", "24.03.2026", "2026-03-24", 2.5,
             "| Serial | Status | Note |\n| CAL-20010 | FAIL | Out |\n| CAL-20011 | FAIL | Out |",
             []),
            ("fc3", "fr", "Laboratoire Rhône", "05/05/2026", "2026-05-05", 10.0,
             "| Serial | Status | Note |\n| CAL-30001 | PASS | OK |\n| CAL-30002 | PASS | OK |\n| CAL-30003 | PASS | OK |\n| CAL-30004 | HOLD | Wait |\n| CAL-30005 | PASS | OK |",
             ["CAL-30001", "CAL-30002", "CAL-30003", "CAL-30005"]),
            ("fc4", "en", "Nordic Metrology", "2026-07-30", "2026-07-30", 1.2,
             "| Serial | Status | Note |\n| CAL-40100 | PASS | Ref CAL-99999 |\n| CAL-40100 | PASS | Retest |",
             ["CAL-40100", "CAL-40100"]),
            ("fc5", "de", "Alpen Kalibrierung", "14.09.2026", "2026-09-14", 3.0,
             "| Serial | Status | Note |\n| CAL-50201 | PASS | OK |\n| cal-50202 | PASS | lower invalid |\n| CAL-50203 | PASS | OK |",
             ["CAL-50201", "CAL-50203"]),
            ("fc6", "en", "Apex Precision", "2026-10-18", "2026-10-18", 0.5,
             "| Serial | Status | Note |\n" + "\n".join(f"| CAL-60{i:03d} | PASS | OK |" for i in range(1, 13)),
             [f"CAL-60{i:03d}" for i in range(1, 13)]),
        ]
        for rid, lang, lab, d_raw, d_iso, tol, tbl_md, serials in f_cases:
            doc = f"CALIBRATION CERTIFICATE\nLab: {lab} | Issued: {d_raw} | Tolerance: {tol} ppm\n{tbl_md}"
            labels = {
                "lab_name": _label(lab, doc=doc, evidence=lab),
                "certificate_date": _label(d_iso, doc=doc, evidence=d_raw),
                "passed_instrument_serials": _label(serials, doc=doc, evidence=serials),
                "tolerance_ppm": _label(tol, doc=doc, evidence=str(tol), unit="ppm"),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_cal_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="factory_calibration_certificate",
                    document_text=doc,
                    fields=f_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

    elif split_name == "confirmation":
        # Confirmation family A: aerospace_part_traceability (version extensions, near-miss IDs, punctuation, duplicates, Unicode)
        a_specs = {
            "airframe_msn": FieldSpec(name="airframe_msn", type=FieldType.TEXT, instructions="Aircraft manufacturer serial number (MSN)."),
            "inspection_date": FieldSpec(name="inspection_date", type=FieldType.DATE, instructions="Traceability audit date (YYYY-MM-DD)."),
            "approved_part_codes": FieldSpec(
                name="approved_part_codes",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact case-sensitive part codes matching AP-[A-Z]{3}-[0-9]{4} (excluding extended hyphen suffixes) in source order, preserving repeats.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"AP-[A-Z]{3}-[0-9]{4}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "forbid_following": r"-[0-9A-Za-z]",
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "null",
                    }
                },
            ),
            "software_baselines": FieldSpec(
                name="software_baselines",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact 3-part avionics versions matching sw[0-9]+.[0-9]+.[0-9]+ (excluding 4-part builds like sw2.1.0.3) in source order.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"sw[0-9]+\.[0-9]+\.[0-9]+",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "forbid_following": r"\.[0-9]",
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "null",
                    }
                },
            ),
            "airworthy_release": FieldSpec(name="airworthy_release", type=FieldType.BOOLEAN, instructions="True if airworthiness release is granted; false if withheld; null if unstated."),
        }
        a_cases = [
            ("ap1", "en", "MSN-8841", "11/03/2026", "2026-03-11",
             "Installed parts: (AP-TRB-1024), AP-NAV-2048, AP-TRB-1024 [duplicate winglet]. Excluded near-misses: ap-trb-1024, AP-TRB-1024-R2, AP-TR-1024. Avionics: sw4.2.1; ignored sw4.2.1.9.",
             ["AP-TRB-1024", "AP-NAV-2048", "AP-TRB-1024"], ["sw4.2.1"], True),
            ("ap2", "es", "MSN-9012", "25/04/2026", "2026-04-25",
             "Piezas verificadas: «AP-HYD-3301» y AP-ENG-4410; no válidas AP-HYD-3301-A ni AP-HYD-33012. Software: sw1.8.0, sw1.8.2 (descartar sw1.8.2.1).",
             ["AP-HYD-3301", "AP-ENG-4410"], ["sw1.8.0", "sw1.8.2"], True),
            ("ap3", "en", "MSN-9104", "07/06/2026", "2026-06-07",
             "No conforming AP part codes logged; only rejected draft AP-XXX-0001-BETA and lowercase sw0.9.1.4 present. Airworthiness release is withheld.",
             None, None, False),
            ("ap4", "es", "MSN-9218", "19/07/2026", "2026-07-19",
             "Componentes: AP-FCS-5510, AP-FCS-5510, AP-APU-6620. Versión aviónica: sw3.10.2, sw3.10.2; no usar sw3.10.2.0. Liberación de aeronavegabilidad: concedida.",
             ["AP-FCS-5510", "AP-FCS-5510", "AP-APU-6620"], ["sw3.10.2", "sw3.10.2"], True),
            ("ap5", "en", "MSN-9350", "02/09/2026", "2026-09-02",
             "Unicode check: pièce AP-LDG-7701/ümlaut; token AP-LDG-7702! Software: sw5.0.0 and SW5.0.1 (uppercase invalid). Release status not finalized in this draft.",
             ["AP-LDG-7701", "AP-LDG-7702"], ["sw5.0.0"], None),
            ("ap6", "es", "MSN-9411", "16/10/2026", "2026-10-16",
             "Lista larga: " + ", ".join(f"AP-WNG-{8000+i}" for i in range(1, 11)) + ". Firmware: sw6.1.0, sw6.2.0. Aeronavegabilidad denegada hasta re-ensayo.",
             [f"AP-WNG-{8000+i}" for i in range(1, 11)], ["sw6.1.0", "sw6.2.0"], False),
            ("ap7", "en", "MSN-9502", "2026-11-04", "2026-11-04",
             "Parts: AP-COM-1122; near-miss AP-COM-112 (short), XAP-COM-1122 (prefix). Avionics: sw2.0.4 (not sw2.0.4.12). Release granted.",
             ["AP-COM-1122"], ["sw2.0.4"], True),
            ("ap8", "es", "MSN-9615", "2026-12-01", "2026-12-01",
             "Sin piezas AP aprobadas en almacén. Versión base instalada: sw7.3.1. Liberación aprobada para vuelo ferry.",
             None, ["sw7.3.1"], True),
        ]
        for rid, lang, msn, d_raw, d_iso, body, parts, sws, rel in a_cases:
            doc = f"AEROSPACE PART TRACEABILITY RECORD\nAirframe: {msn} | Inspection: {d_raw}\n{body}"
            labels = {
                "airframe_msn": _label(msn, doc=doc, evidence=msn),
                "inspection_date": _label(d_iso, doc=doc, evidence=d_raw),
                "approved_part_codes": _label(parts, doc=doc, evidence=parts) if parts is not None else _label(None, status=ValueStatus.MISSING),
                "software_baselines": _label(sws, doc=doc, evidence=sws) if sws is not None else _label(None, status=ValueStatus.MISSING),
                "airworthy_release": _label(rel) if rel is not None else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="aerospace_part_traceability",
                    document_text=doc,
                    fields=a_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # Confirmation family B: railway_signaling_audit (scoped table + distractor rows + unordered deduplicated set + empty_list)
        r_specs = {
            "corridor_name": FieldSpec(name="corridor_name", type=FieldType.TEXT, instructions="Railway corridor name."),
            "audit_date": FieldSpec(name="audit_date", type=FieldType.DATE, instructions="Signaling inspection date (YYYY-MM-DD)."),
            "active_signal_set": FieldSpec(
                name="active_signal_set",
                type=FieldType.LIST,
                items="text",
                ordered=False,
                instructions="Unique set of signal IDs matching SIG-[0-9]{3}[A-Z] from table rows where State is ACTIVE (unordered, deduplicated; empty list if none).",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"SIG-[0-9]{3}[A-Z]",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "scope": {"type": "table_column", "header": "SignalID", "filter_column": "State", "filter_equals": "ACTIVE"},
                        "deduplicate": True,
                        "ordered": False,
                        "empty_behavior": "empty_list",
                    }
                },
            ),
            "inspection_status": FieldSpec(name="inspection_status", type=FieldType.ENUM, enum=["compliant", "remediation_required", "suspended"], instructions="Overall signaling compliance verdict."),
        }
        r_cases = [
            ("rs1", "en", "North-South Mainline", "14/02/2026", "2026-02-14", "compliant",
             "| SignalID | State | Remarks |\n| SIG-104A | ACTIVE | Nominal |\n| SIG-105B | BYPASSED | Maint |\n| SIG-104A | ACTIVE | Relay B |\n| SIG-209C | ACTIVE | Nominal |",
             ["SIG-104A", "SIG-209C"]),
            ("rs2", "pl", "Linia Katowice-Kraków", "28.03.2026", "2026-03-28", "suspended",
             "| SignalID | State | Remarks |\n| SIG-310D | FAULT | Brak zasilania |\n| SIG-311E | BYPASSED | Modernizacja |",
             []),
            ("rs3", "en", "East Coast Freight", "09/05/2026", "2026-05-09", "remediation_required",
             "| SignalID | State | Remarks |\n| SIG-401A | ACTIVE | Next SIG-999Z |\n| SIG-402B | ACTIVE | OK |\n| SIG-403C | FAULT | Check |\n| SIG-404D | ACTIVE | OK |",
             ["SIG-401A", "SIG-402B", "SIG-404D"]),
            ("rs4", "pl", "Magistrala Pomorska", "17.06.2026", "2026-06-17", "compliant",
             "| SignalID | State | Remarks |\n| SIG-501K | ACTIVE | Sprawne |\n| sig-502k | ACTIVE | błędny format |\n| SIG-503M | ACTIVE | Sprawne |",
             ["SIG-501K", "SIG-503M"]),
            ("rs5", "en", "Alpine Tunnel Link", "2026-08-03", "2026-08-03", "compliant",
             "| SignalID | State | Remarks |\n| SIG-610A | ACTIVE | OK |\n| SIG-611B | ACTIVE | OK |\n| SIG-610A | ACTIVE | Dup |\n| SIG-612C | DECOMMISSIONED | Old |",
             ["SIG-610A", "SIG-611B"]),
            ("rs6", "pl", "Trasa Zachodnia", "22.09.2026", "2026-09-22", "remediation_required",
             "| SignalID | State | Remarks |\n| SIG-701R | ACTIVE | OK |\n| SIG-702S | FAULT | Naprawa |\n| SIG-703T | ACTIVE | OK |",
             ["SIG-701R", "SIG-703T"]),
            ("rs7", "en", "Midland Loop", "2026-10-12", "2026-10-12", "compliant",
             "| SignalID | State | Remarks |\n" + "\n".join(f"| SIG-80{i}A | ACTIVE | OK |" for i in range(1, 9)),
             [f"SIG-80{i}A" for i in range(1, 9)]),
            ("rs8", "en", "Harbor Spur", "2026-11-19", "2026-11-19", "suspended",
             "All signals taken offline.\n| SignalID | State | Remarks |\n| SIG-901X | OFFLINE | Shut |",
             []),
        ]
        for rid, lang, corr, d_raw, d_iso, verdict, tbl_md, sigs in r_cases:
            doc = f"RAILWAY SIGNALING AUDIT\nCorridor: {corr} | Date: {d_raw} | Verdict: {verdict}\n{tbl_md}"
            labels = {
                "corridor_name": _label(corr, doc=doc, evidence=corr),
                "audit_date": _label(d_iso, doc=doc, evidence=d_raw),
                "active_signal_set": _label(sigs, doc=doc, evidence=sigs),
                "inspection_status": _label(verdict, doc=doc, evidence=verdict),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="railway_signaling_audit",
                    document_text=doc,
                    fields=r_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # Confirmation family C: software_sbom_advisory (BOTH long explicit-pattern CVE list AND separate SEMANTIC list!)
        s_specs = {
            "advisory_id": FieldSpec(name="advisory_id", type=FieldType.TEXT, instructions="Security advisory identifier."),
            "cvss_score": FieldSpec(name="cvss_score", type=FieldType.NUMBER, instructions="Maximum CVSS v3.1 base score."),
            "cve_identifiers": FieldSpec(
                name="cve_identifiers",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact CVE identifiers matching CVE-[0-9]{4}-[0-9]{4,5} inside the Exploited CVEs section in source order.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"CVE-[0-9]{4}-[0-9]{4,5}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "scope": {"type": "section_header", "start_header": "Exploited CVEs:", "stop_headers": ["Mitigations:", "References:"]},
                        "deduplicate": False,
                        "ordered": True,
                        "empty_behavior": "null",
                    }
                },
            ),
            "affected_components": FieldSpec(
                name="affected_components",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="Semantic list of software components or services explicitly reported as vulnerable (do NOT include unaffected components).",
                # Intentionally NO explicit_pattern_list -> must route to Flash slot!
            ),
            "severity_tier": FieldSpec(name="severity_tier", type=FieldType.ENUM, enum=["critical", "high", "medium", "low"], instructions="Advisory severity tier."),
        }
        s_cases = [
            ("sb1", "en", "ADV-2026-1001", 9.8, "critical",
             "Affected services: Auth Gateway and Token Signer (Billing Worker is unaffected).\nExploited CVEs:\nCVE-2026-10001, CVE-2026-10002, cve-2026-99999 (lowercase invalid).\nReferences:\nHistorical CVE-2021-44228.",
             ["CVE-2026-10001", "CVE-2026-10002"], ["Auth Gateway", "Token Signer"]),
            ("sb2", "nl", "ADV-2026-1002", 8.1, "high",
             "Kwetsbare componenten: Edge Proxy en Session Cache (Metrics Exporter is niet getroffen).\nExploited CVEs:\n" + ", ".join(f"CVE-2026-{20001+i}" for i in range(14)) + "\nMitigations:\nUpgrade immediately.",
             [f"CVE-2026-{20001+i}" for i in range(14)], ["Edge Proxy", "Session Cache"]),
            ("sb3", "en", "ADV-2026-1003", 5.3, "medium",
             "Vulnerable module: PDF Renderer (Image Scaler is unaffected).\nExploited CVEs:\nNone confirmed at publication.\nReferences:\nSee CVE-2025-1111.",
             None, ["PDF Renderer"]),
            ("sb4", "nl", "ADV-2026-1004", 7.5, "high",
             "Kwetsbare modules: TLS Terminator, OAuth Broker en Webhook Relay.\nExploited CVEs:\nCVE-2026-3041, CVE-2026-3042, CVE-2026-3041.\nMitigations:\nRotate keys.",
             ["CVE-2026-3041", "CVE-2026-3042", "CVE-2026-3041"], ["TLS Terminator", "OAuth Broker", "Webhook Relay"]),
            ("sb5", "en", "ADV-2026-1005", 9.1, "critical",
             "Affected components: Kernel Netfilter and DNS Resolver (Audit Logger is not affected).\nExploited CVEs:\nCVE-2026-41001; CVE-2026-41002; CVE-2026-41003; CVE-2026-41004.\nReferences:\nAdvisory archive.",
             ["CVE-2026-41001", "CVE-2026-41002", "CVE-2026-41003", "CVE-2026-41004"], ["Kernel Netfilter", "DNS Resolver"]),
            ("sb6", "en", "ADV-2026-1006", 3.7, "low",
             "Affected service: Legacy Report CLI.\nExploited CVEs:\nCVE-2026-5012.\nMitigations:\nRestrict local shell.",
             ["CVE-2026-5012"], ["Legacy Report CLI"]),
            ("sb7", "nl", "ADV-2026-1007", 8.8, "high",
             "Kwetsbaar: Queue Consumer en Batch Scheduler (Admin UI is veilig).\nExploited CVEs:\nCVE-2026-6101, CVE-2026-6102.\nReferences:\nCVE-2020-0001.",
             ["CVE-2026-6101", "CVE-2026-6102"], ["Queue Consumer", "Batch Scheduler"]),
            ("sb8", "en", "ADV-2026-1008", 6.5, "medium",
             "Vulnerable services: GraphQL Router and Schema Registry.\nExploited CVEs:\nCVE-2026-7201, CVE-2026-7202, CVE-2026-7203.\nMitigations:\nEnable depth limit.",
             ["CVE-2026-7201", "CVE-2026-7202", "CVE-2026-7203"], ["GraphQL Router", "Schema Registry"]),
        ]
        for rid, lang, adv, cvss, sev, body, cves, comps in s_cases:
            doc = f"SECURITY SBOM ADVISORY {adv}\nSeverity: {sev} | CVSS: {cvss}\n{body}"
            labels = {
                "advisory_id": _label(adv, doc=doc, evidence=adv),
                "cvss_score": _label(cvss, doc=doc, evidence=str(cvss)),
                "cve_identifiers": _label(cves, doc=doc, evidence=cves) if cves is not None else _label(None, status=ValueStatus.MISSING),
                "affected_components": _label(comps, doc=doc, evidence=comps),
                "severity_tier": _label(sev, doc=doc, evidence=sev),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="software_sbom_advisory",
                    document_text=doc,
                    fields=s_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

    return records


def _build_duration_and_general_families(split_name: str) -> list[CanonicalRecord]:
    """Build prospective duration-focused and diverse general multi-type families."""
    records: list[CanonicalRecord] = []
    split = SplitName.CALIBRATION if split_name == "calibration" else SplitName.VALIDATION

    if split_name == "search":
        # 1. cloud_sla_incident_ticket (derived timestamp durations incl. UTC/DST + scoped explicit-pattern error codes)
        c_specs = {
            "incident_id": FieldSpec(name="incident_id", type=FieldType.TEXT, instructions="Cloud incident ticket ID."),
            "outage_duration": FieldSpec(
                name="outage_duration",
                type=FieldType.DURATION,
                instructions="Exact elapsed outage duration derived from Window Start to Window End in ISO 8601 format; ambiguous if end precedes start or timezone is missing across zones.",
                constraints={
                    "duration_contract": {
                        "version": "1.0",
                        "representation": "iso8601",
                        "exhaustive": True,
                        "derived_interval": {
                            "start_label": "Window Start:",
                            "end_label": "Window End:",
                            "convention": "elapsed_instants",
                        },
                    }
                },
            ),
            "error_codes": FieldSpec(
                name="error_codes",
                type=FieldType.LIST,
                items="text",
                ordered=False,
                instructions="Unique unordered list of error codes matching ERR-[0-9]{3} in the Observed Errors section.",
                constraints={
                    "explicit_pattern_list": {
                        "version": "1.0",
                        "exhaustive": True,
                        "pattern": r"ERR-[0-9]{3}",
                        "case_sensitive": True,
                        "boundary": "unicode_word",
                        "scope": {"type": "section_header", "start_header": "Observed Errors:", "stop_headers": ["SLA Notes:"]},
                        "deduplicate": True,
                        "ordered": False,
                        "empty_behavior": "null",
                    }
                },
            ),
            "sla_breached": FieldSpec(name="sla_breached", type=FieldType.BOOLEAN, instructions="True if SLA was breached; false if explicitly within SLA; null if unstated."),
        }
        c_cases = [
            ("cs1", "en", "INC-901", "Window Start: 2026-03-08T01:30:00 America/New_York\nWindow End: 2026-03-08T04:30:00 America/New_York", "PT2H", ValueStatus.PRESENT,
             "Observed Errors:\nERR-502, ERR-504, ERR-502\nSLA Notes:\nSpring-forward DST transition! SLA was breached.", ["ERR-502", "ERR-504"], True),
            ("cs2", "en", "INC-902", "Window Start: 2026-11-01T00:30:00 America/New_York\nWindow End: 2026-11-01T02:30:00 America/New_York", "PT3H", ValueStatus.PRESENT,
             "Observed Errors:\nERR-503\nSLA Notes:\nFall-back DST transition! SLA was breached.", ["ERR-503"], True),
            ("cs3", "ja", "INC-903", "Window Start: 2026-05-10T10:00:00+09:00\nWindow End: 2026-05-10T10:45:00+09:00", "PT45M", ValueStatus.PRESENT,
             "Observed Errors:\nERR-429\nSLA Notes:\nSLA違反なし（基準内）。", ["ERR-429"], False),
            ("cs4", "ko", "INC-904", "Window Start: 2026-06-15T14:00:00Z\nWindow End: 2026-06-15T14:00:00Z", "PT0S", ValueStatus.PRESENT,
             "Observed Errors:\nNone.\nSLA Notes:\n즉시 복구되어 SLA 위반 없음.", None, False),
            ("cs5", "en", "INC-905", "Window Start: 2026-07-01T12:00:00Z\nWindow End: 2026-07-01T11:30:00Z", None, ValueStatus.AMBIGUOUS,
             "Observed Errors:\nERR-500\nSLA Notes:\nCorrupted clock timestamps (end precedes start). SLA breach undetermined.", ["ERR-500"], None),
            ("cs6", "en", "INC-906", "Window Start: 2026-08-12T09:15:00+02:00\nWindow End: 2026-08-12T10:00:00Z", "PT2H45M", ValueStatus.PRESENT,
             "Observed Errors:\nERR-502, ERR-503\nSLA Notes:\nCross-timezone UTC conversion. SLA breached.", ["ERR-502", "ERR-503"], True),
        ]
        for rid, lang, inc, win, iso_d, d_stat, body, errs, breached in c_cases:
            doc = f"CLOUD INCIDENT POSTMORTEM {inc}\n{win}\n{body}"
            labels = {
                "incident_id": _label(inc, doc=doc, evidence=inc),
                "outage_duration": _label(iso_d, doc=doc, evidence=win) if d_stat == ValueStatus.PRESENT else _label(None, status=d_stat),
                "error_codes": _label(errs, doc=doc, evidence=errs) if errs is not None else _label(None, status=ValueStatus.MISSING),
                "sla_breached": _label(breached) if breached is not None else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_search_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="cloud_sla_incident_ticket",
                    document_text=doc,
                    fields=c_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 2. port_berth_schedule (multilingual durations, relative offsets, zero, calendar-month-to-seconds ambiguity)
        pb_specs = {
            "berth_code": FieldSpec(name="berth_code", type=FieldType.TEXT, instructions="Port berth identifier."),
            "turnaround_duration": FieldSpec(
                name="turnaround_duration",
                type=FieldType.DURATION,
                instructions="Exact vessel turnaround duration in ISO 8601 format (exclude notice offsets and distractors).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
            ),
            "arrival_offset": FieldSpec(
                name="arrival_offset",
                type=FieldType.DURATION,
                instructions="Relative interval until scheduled vessel arrival (ISO 8601 duration, e.g. 'in 3 weeks' -> P3W).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
            ),
            "pilot_required": FieldSpec(name="pilot_required", type=FieldType.BOOLEAN, instructions="True if harbor pilot is required; false if exempt."),
        }
        pb_cases = [
            ("pb1", "en", "BERTH-A4", "Vessel arrives in three weeks. Target turnaround time is 18 hours. Standard port audit occurs every 90 days. Harbor pilot is required.",
             "PT18H", "18 hours", "P3W", "three weeks", True),
            ("pb2", "pt", "CAIS-B2", "Navio chega em 10 dias. Tempo de operação no berço: 2 dias. Praticagem obrigatória.",
             "P2D", "2 dias", "P10D", "10 dias", True),
            ("pb3", "nl", "KADE-C7", "Aankomst over 48 uur. Omlooptijd: 6,5 uur. Loods is uitdrukkelijk niet vereist.",
             "PT6.5H", "6,5 uur", "PT48H", "48 uur", False),
            ("pb4", "en", "BERTH-D1", "Direct transshipment with zero turnaround delay (0 minutes). Vessel due within 5 days. Pilot not required.",
             "PT0S", "0 minutes", "P5D", "5 days", False),
            ("pb5", "pt", "CAIS-E9", "Chegada prevista em 2 semanas. Tempo de operação não definido neste aviso. Prático obrigatório.",
             None, None, "P2W", "2 semanas", True),
            ("pb6", "en", "BERTH-F3", "Vessel arrives in 14 days. Turnaround time is approximately 12 to 18 hours depending on tide. Pilot required.",
             None, None, "P14D", "14 days", True),
        ]
        for rid, lang, berth, body, turn_d, turn_ev, arr_d, arr_ev, pilot in pb_cases:
            doc = f"PORT BERTH DISPATCH // {berth}\n{body}"
            t_status = ValueStatus.AMBIGUOUS if "approximately" in body else (ValueStatus.PRESENT if turn_d else ValueStatus.MISSING)
            labels = {
                "berth_code": _label(berth, doc=doc, evidence=berth),
                "turnaround_duration": _label(turn_d, doc=doc, evidence=turn_ev) if t_status == ValueStatus.PRESENT else _label(None, status=t_status),
                "arrival_offset": _label(arr_d, doc=doc, evidence=arr_ev),
                "pilot_required": _label(pilot),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_search_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="port_berth_schedule",
                    document_text=doc,
                    fields=pb_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 3. municipal_zoning_variance (semantic list without pattern, missing/ambiguous, booleans)
        mz_specs = {
            "parcel_id": FieldSpec(name="parcel_id", type=FieldType.TEXT, instructions="Municipal parcel identifier."),
            "hearing_date": FieldSpec(name="hearing_date", type=FieldType.DATE, instructions="Zoning board hearing date (YYYY-MM-DD)."),
            "setback_meters": FieldSpec(name="setback_meters", type=FieldType.NUMBER, unit="m", instructions="Approved setback distance in meters."),
            "variance_conditions": FieldSpec(name="variance_conditions", type=FieldType.LIST, items="text", instructions="List of conditions attached to the zoning variance approval."),
            "decision": FieldSpec(name="decision", type=FieldType.ENUM, enum=["approved", "denied", "deferred"], instructions="Board decision."),
        }
        mz_cases = [
            ("mz1", "en", "PARCEL-4410", "12/03/2026", "2026-03-12", 4.5, ["Acoustic fence", "Stormwater basin"], "approved"),
            ("mz2", "fr", "PARCEL-4411", "24/04/2026", "2026-04-24", 3.0, ["Haie végétale", "Accès pompiers"], "approved"),
            ("mz3", "es", "PARCEL-4412", "05/06/2026", "2026-06-05", None, None, "denied"),
            ("mz4", "en", "PARCEL-4413", "18/07/2026", "2026-07-18", 6.0, ["Native tree buffer"], "approved"),
            ("mz5", "fr", "PARCEL-4414", "09/09/2026", "2026-09-09", 5.2, ["Éclairage réduit", "Stationnement vélos"], "deferred"),
            ("mz6", "es", "PARCEL-4415", "2026-10-22", "2026-10-22", 2.5, ["Muro perimetral"], "approved"),
        ]
        for rid, lang, pid, d_raw, d_iso, sb, conds, dec in mz_cases:
            sb_line = f"Setback: {sb} m" if sb is not None else "Setback: not granted"
            c_line = "Conditions: " + "; ".join(conds) if conds else "Conditions: none (application denied)."
            doc = f"MUNICIPAL ZONING BOARD ORDER\nParcel: {pid} | Hearing: {d_raw} | Decision: {dec}\n{sb_line}\n{c_line}"
            labels = {
                "parcel_id": _label(pid, doc=doc, evidence=pid),
                "hearing_date": _label(d_iso, doc=doc, evidence=d_raw),
                "setback_meters": _label(sb, doc=doc, evidence=str(sb), unit="m") if sb is not None else _label(None, status=ValueStatus.MISSING),
                "variance_conditions": _label(conds, doc=doc, evidence=conds) if conds else _label(None, status=ValueStatus.MISSING),
                "decision": _label(dec, doc=doc, evidence=dec),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_search_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="municipal_zoning_variance",
                    document_text=doc,
                    fields=mz_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

    elif split_name == "calibration":
        # 1. grid_substation_outage (derived timestamps + unordered breaker IDs)
        g_specs = {
            "substation_id": FieldSpec(name="substation_id", type=FieldType.TEXT, instructions="Electrical substation identifier."),
            "restoration_duration": FieldSpec(
                name="restoration_duration",
                type=FieldType.DURATION,
                instructions="Elapsed restoration time from Trip Time to Restore Time (ISO 8601).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "derived_interval": {"start_label": "Trip Time:", "end_label": "Restore Time:", "convention": "elapsed_instants"}}},
            ),
            "tripped_breakers": FieldSpec(
                name="tripped_breakers",
                type=FieldType.LIST,
                items="text",
                ordered=False,
                instructions="Unique unordered breaker IDs matching BRK-[0-9]{2}[A-Z] in the Tripped Breakers line.",
                constraints={"explicit_pattern_list": {"version": "1.0", "exhaustive": True, "pattern": r"BRK-[0-9]{2}[A-Z]", "case_sensitive": True, "boundary": "unicode_word", "scope": {"type": "line_prefix", "prefixes": ["Tripped Breakers:"]}, "deduplicate": True, "ordered": False, "empty_behavior": "null"}},
            ),
            "load_mw": FieldSpec(name="load_mw", type=FieldType.NUMBER, unit="MW", instructions="Interrupted load in megawatts."),
        }
        g_cases = [
            ("gs1", "en", "SUB-NORTH-1", "Trip Time: 2026-03-08T01:00:00 America/New_York\nRestore Time: 2026-03-08T04:00:00 America/New_York", "PT2H", "Tripped Breakers: BRK-11A, BRK-12B, BRK-11A", ["BRK-11A", "BRK-12B"], 42.5),
            ("gs2", "it", "SUB-MILANO-4", "Trip Time: 2026-04-12T08:15:00+02:00\nRestore Time: 2026-04-12T09:00:00+02:00", "PT45M", "Tripped Breakers: BRK-21C", ["BRK-21C"], 18.0),
            ("gs3", "pt", "SUB-PORTO-2", "Trip Time: 2026-05-20T22:30:00Z\nRestore Time: 2026-05-21T01:00:00Z", "PT2H30M", "Tripped Breakers: BRK-31D, BRK-32E", ["BRK-31D", "BRK-32E"], 64.2),
            ("gs4", "en", "SUB-WEST-9", "Trip Time: 2026-06-04T12:00:00Z\nRestore Time: 2026-06-04T12:00:00Z", "PT0S", "Tripped Breakers: none", None, 0.0),
            ("gs5", "it", "SUB-ROMA-7", "Trip Time: 2026-07-11T15:00:00+02:00\nRestore Time: 2026-07-11T16:20:00+02:00", "PT1H20M", "Tripped Breakers: BRK-41F, BRK-42G", ["BRK-41F", "BRK-42G"], 31.4),
            ("gs6", "pt", "SUB-LISBOA-3", "Trip Time: 2026-11-01T00:45:00 America/New_York\nRestore Time: 2026-11-01T02:15:00 America/New_York", "PT2H30M", "Tripped Breakers: BRK-51H", ["BRK-51H"], 55.0),
        ]
        for rid, lang, sub, win, iso_d, brk_line, brks, mw in g_cases:
            doc = f"GRID SUBSTATION EVENT LOG\nSubstation: {sub} | Interrupted Load: {mw} MW\n{win}\n{brk_line}\nBackup Breakers: BRK-99Z (standby)."
            labels = {
                "substation_id": _label(sub, doc=doc, evidence=sub),
                "restoration_duration": _label(iso_d, doc=doc, evidence=win),
                "tripped_breakers": _label(brks, doc=doc, evidence=brks) if brks else _label(None, status=ValueStatus.MISSING),
                "load_mw": _label(mw, doc=doc, evidence=str(mw), unit="MW"),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_cal_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="grid_substation_outage",
                    document_text=doc,
                    fields=g_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 2. grant_review_summary (semantic list + nested object + multilingual dates)
        gr_specs = {
            "grant_id": FieldSpec(name="grant_id", type=FieldType.TEXT, instructions="Grant application identifier."),
            "submission_date": FieldSpec(name="submission_date", type=FieldType.DATE, instructions="Application submission date (YYYY-MM-DD)."),
            "award_amount_eur": FieldSpec(name="award_amount_eur", type=FieldType.NUMBER, unit="EUR", instructions="Recommended award amount in EUR."),
            "principal_investigator": FieldSpec(
                name="principal_investigator",
                type=FieldType.OBJECT,
                instructions="Principal investigator name and host university.",
                properties={
                    "name": FieldSpec(name="name", type=FieldType.TEXT, instructions="Full name of the PI."),
                    "institution": FieldSpec(name="institution", type=FieldType.TEXT, instructions="Host institution name."),
                },
            ),
            "review_panel_tags": FieldSpec(name="review_panel_tags", type=FieldType.LIST, items="text", instructions="Research domains assigned by the review panel."),
            "funding_tier": FieldSpec(name="funding_tier", type=FieldType.ENUM, enum=["full", "partial", "rejected"], instructions="Funding recommendation tier."),
        }
        gr_cases = [
            ("gr1", "en", "ERC-2026-110", "14/01/2026", "2026-01-14", 450000, "Dr. Hannah Lind", "Uppsala University", ["Photonics", "Cryogenics"], "full"),
            ("gr2", "pl", "NCN-2026-220", "28.02.2026", "2026-02-28", 180000, "Prof. Marek Nowak", "University of Warsaw", ["Quantum Optics"], "partial"),
            ("gr3", "ja", "JSPS-2026-330", "2026年4月5日", "2026-04-05", None, "Dr. Kenji Sato", "Kyoto University", ["Robotics", "Control Theory"], "rejected"),
            ("gr4", "en", "ERC-2026-440", "19/05/2026", "2026-05-19", 620000, "Prof. Clara Rossi", "ETH Zurich", ["Catalysis", "Electrochemistry"], "full"),
            ("gr5", "pl", "NCN-2026-550", "03.07.2026", "2026-07-03", 95000, "Dr. Ewa Kowalska", "Jagiellonian University", ["Genomics"], "partial"),
            ("gr6", "ja", "JSPS-2026-660", "2026年8月21日", "2026-08-21", 310000, "Prof. Yumi Tanaka", "Osaka University", ["Materials Science", "Thermoelectrics"], "full"),
        ]
        for rid, lang, gid, d_raw, d_iso, eur, pi, inst, tags, tier in gr_cases:
            amt_s = f"EUR {eur}" if eur is not None else "No funding awarded"
            doc = (
                f"RESEARCH GRANT PANEL MEMO [{gid}]\n"
                f"Submitted: {d_raw} | Recommendation: {tier} | Award: {amt_s}\n"
                f"PI: {pi} ({inst})\n"
                f"Assigned Domains: {', '.join(tags)}"
            )
            labels = {
                "grant_id": _label(gid, doc=doc, evidence=gid),
                "submission_date": _label(d_iso, doc=doc, evidence=d_raw),
                "award_amount_eur": _label(eur, doc=doc, evidence=str(eur), unit="EUR") if eur is not None else _label(None, status=ValueStatus.MISSING),
                "principal_investigator": _label({"name": pi, "institution": inst}),
                "review_panel_tags": _label(tags, doc=doc, evidence=tags),
                "funding_tier": _label(tier, doc=doc, evidence=tier),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_cal_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="grant_review_summary",
                    document_text=doc,
                    fields=gr_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 3. hotel_group_block_contract (multilingual durations, relative offsets, zero, boolean negation)
        hb_specs = {
            "hotel_name": FieldSpec(name="hotel_name", type=FieldType.TEXT, instructions="Property name."),
            "room_count": FieldSpec(name="room_count", type=FieldType.NUMBER, integer=True, instructions="Number of blocked guest rooms."),
            "cancellation_window_days": FieldSpec(
                name="cancellation_window_days",
                type=FieldType.DURATION,
                unit="days",
                integer=True,
                instructions="Penalty-free cancellation notice window in whole integer days.",
                constraints={"duration_contract": {"version": "1.0", "representation": "numeric", "unit": "days", "integer": True, "exhaustive": False}},
            ),
            "deposit_refundable": FieldSpec(name="deposit_refundable", type=FieldType.BOOLEAN, instructions="True if deposit is refundable; false if non-refundable; null if unstated."),
        }
        hb_cases = [
            ("hb1", "en", "Grand Harbor Hotel", 45, "Penalty-free cancellation allowed up to 21 days prior to check-in. Deposit is fully refundable.", 21, "21 days", True),
            ("hb2", "zh", "东方花园酒店", 30, "入住前14天可免费取消。定金不予退还。", 14, "14天", False),
            ("hb3", "ko", "서울 스카이 호텔", 60, "체크인 2주 전까지 무료 취소 가능. 보증금은 환불 불가입니다.", 14, "2주", False),
            ("hb4", "en", "Alpine Lodge", 20, "Zero-day cancellation window (0 days, same-day cancel allowed). Deposit is refundable.", 0, "0 days", True),
            ("hb5", "zh", "滨海会议酒店", 80, "取消政策未在本确认函中注明。定金可全额退还。", None, None, True),
            ("hb6", "ko", "부산 오션 리조트", 25, "체크인 30일 전까지 무료 취소. 보증금 환불 조건은 별도 협의.", 30, "30일", None),
        ]
        for rid, lang, hotel, rooms, body, days, ev_d, ref in hb_cases:
            doc = f"GROUP BLOCK AGREEMENT\nProperty: {hotel} | Blocked Rooms: {rooms}\n{body}"
            labels = {
                "hotel_name": _label(hotel, doc=doc, evidence=hotel),
                "room_count": _label(rooms, doc=doc, evidence=str(rooms)),
                "cancellation_window_days": _label(days, doc=doc, evidence=ev_d, unit="days") if days is not None else _label(None, status=ValueStatus.MISSING),
                "deposit_refundable": _label(ref) if ref is not None else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_cal_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="hotel_group_block_contract",
                    document_text=doc,
                    fields=hb_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

    elif split_name == "confirmation":
        # 1. datacenter_change_window (derived timestamp durations incl. DST + invalid + scoped explicit-pattern hosts)
        dc_specs = {
            "change_ticket": FieldSpec(name="change_ticket", type=FieldType.TEXT, instructions="Datacenter change request ticket ID."),
            "maintenance_duration": FieldSpec(
                name="maintenance_duration",
                type=FieldType.DURATION,
                instructions="Exact elapsed maintenance duration between Change Start and Change End (ISO 8601); ambiguous if timestamps are invalid or missing timezone.",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "derived_interval": {"start_label": "Change Start:", "end_label": "Change End:", "convention": "elapsed_instants"}}},
            ),
            "target_hosts": FieldSpec(
                name="target_hosts",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact hostnames matching dc[0-9]{2}-srv-[0-9]{3} in the Target Hosts line.",
                constraints={"explicit_pattern_list": {"version": "1.0", "exhaustive": True, "pattern": r"dc[0-9]{2}-srv-[0-9]{3}", "case_sensitive": True, "boundary": "unicode_word", "scope": {"type": "line_prefix", "prefixes": ["Target Hosts:"]}, "deduplicate": False, "ordered": True, "empty_behavior": "null"}},
            ),
            "rollback_tested": FieldSpec(name="rollback_tested", type=FieldType.BOOLEAN, instructions="True if rollback plan was tested; false if explicitly not tested; null if unstated."),
        }
        dc_cases = [
            ("dc1", "en", "CHG-2026-101", "Change Start: 2026-03-08T01:15:00 America/New_York\nChange End: 2026-03-08T04:45:00 America/New_York", "PT2H30M", ValueStatus.PRESENT, "Target Hosts: dc01-srv-101, dc01-srv-102", ["dc01-srv-101", "dc01-srv-102"], True),
            ("dc2", "en", "CHG-2026-102", "Change Start: 2026-11-01T00:30:00 America/New_York\nChange End: 2026-11-01T03:00:00 America/New_York", "PT3H30M", ValueStatus.PRESENT, "Target Hosts: dc02-srv-204", ["dc02-srv-204"], True),
            ("dc3", "ja", "CHG-2026-103", "Change Start: 2026-05-12T02:00:00+09:00\nChange End: 2026-05-12T03:45:00+09:00", "PT1H45M", ValueStatus.PRESENT, "Target Hosts: dc03-srv-301, dc03-srv-302, dc03-srv-301", ["dc03-srv-301", "dc03-srv-302", "dc03-srv-301"], False),
            ("dc4", "en", "CHG-2026-104", "Change Start: 2026-06-01T00:00:00Z\nChange End: 2026-06-01T00:00:00Z", "PT0S", ValueStatus.PRESENT, "Target Hosts: none", None, True),
            ("dc5", "en", "CHG-2026-105", "Change Start: 2026-07-10T10:00:00Z\nChange End: 2026-07-10T09:00:00Z", None, ValueStatus.AMBIGUOUS, "Target Hosts: dc05-srv-501", ["dc05-srv-501"], False),
            ("dc6", "ja", "CHG-2026-106", "Change Start: 2026-08-20T06:00:00+02:00\nChange End: 2026-08-20T06:30:00Z", "PT2H30M", ValueStatus.PRESENT, "Target Hosts: dc06-srv-601, dc06-srv-602", ["dc06-srv-601", "dc06-srv-602"], True),
            ("dc7", "en", "CHG-2026-107", "Change Start: 2026-09-14T22:00:00\nChange End: 2026-09-15T01:00:00 America/Chicago", None, ValueStatus.AMBIGUOUS, "Target Hosts: dc07-srv-701", ["dc07-srv-701"], None),
            ("dc8", "ja", "CHG-2026-108", "Change Start: 2026-10-05T13:00:00+09:00\nChange End: 2026-10-05T13:20:00+09:00", "PT20M", ValueStatus.PRESENT, "Target Hosts: dc08-srv-801", ["dc08-srv-801"], True),
        ]
        for rid, lang, tkt, win, iso_d, d_stat, hline, hosts, rb in dc_cases:
            rb_s = "Rollback plan tested in staging." if rb is True else ("Rollback plan was NOT tested." if rb is False else "Rollback testing status not reported.")
            doc = f"DATACENTER CHANGE CONTROL {tkt}\n{win}\n{hline}\nBackup Hosts: dc99-srv-999.\n{rb_s}"
            labels = {
                "change_ticket": _label(tkt, doc=doc, evidence=tkt),
                "maintenance_duration": _label(iso_d, doc=doc, evidence=win) if d_stat == ValueStatus.PRESENT else _label(None, status=d_stat),
                "target_hosts": _label(hosts, doc=doc, evidence=hosts) if hosts else _label(None, status=ValueStatus.MISSING),
                "rollback_tested": _label(rb) if rb is not None else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="datacenter_change_window",
                    document_text=doc,
                    fields=dc_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 2. clinical_dosing_protocol (exact decimal & ISO durations, multilingual, zero, calendar-month-to-seconds ambiguity, competing)
        cd_specs = {
            "protocol_code": FieldSpec(name="protocol_code", type=FieldType.TEXT, instructions="Clinical dosing protocol code."),
            "infusion_duration": FieldSpec(
                name="infusion_duration",
                type=FieldType.DURATION,
                instructions="Exact intravenous infusion duration in ISO 8601 format (exclude washout or follow-up distractors).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Infusion Time:", "Durata infusione:"]}}},
            ),
            "dosage_mg": FieldSpec(name="dosage_mg", type=FieldType.NUMBER, unit="mg", instructions="Single administered dose in milligrams."),
            "route_of_admin": FieldSpec(name="route_of_admin", type=FieldType.ENUM, enum=["intravenous", "subcutaneous", "oral"], instructions="Administration route."),
            "fasting_required": FieldSpec(name="fasting_required", type=FieldType.BOOLEAN, instructions="True if pre-dose fasting is required; false if explicitly not required; null if unstated."),
        }
        cd_cases = [
            ("cd1", "en", "DOS-2026-A1", "Infusion Time: 1.5 hours.", "PT1.5H", "1.5 hours", ValueStatus.PRESENT, 250, "intravenous", True),
            ("cd2", "it", "DOS-2026-A2", "Durata infusione: 45 minuti.", "PT45M", "45 minuti", ValueStatus.PRESENT, 120, "intravenous", False),
            ("cd3", "en", "DOS-2026-A3", "Infusion Time: 0 seconds (rapid bolus push).", "PT0S", "0 seconds", ValueStatus.PRESENT, 50, "subcutaneous", False),
            ("cd4", "it", "DOS-2026-A4", "Durata infusione: 2,5 ore.", "PT2.5H", "2,5 ore", ValueStatus.PRESENT, 500, "intravenous", True),
            ("cd5", "en", "DOS-2026-A5", "Infusion Time: 2 hours and 15 minutes.", "PT2H15M", "2 hours and 15 minutes", ValueStatus.PRESENT, 300, "intravenous", None),
            ("cd6", "en", "DOS-2026-A6", "Infusion Time: approximately 30 to 60 minutes.", None, None, ValueStatus.AMBIGUOUS, 100, "intravenous", True),
            ("cd7", "it", "DOS-2026-A7", "Durata infusione: non applicabile (compresse).", None, None, ValueStatus.MISSING, 75, "oral", False),
            ("cd8", "en", "DOS-2026-A8", "Infusion Time: 90 minutes.", "PT90M", "90 minutes", ValueStatus.PRESENT, 400, "intravenous", True),
        ]
        for rid, lang, code, inf_line, iso_d, ev_d, d_stat, mg, route, fast in cd_cases:
            f_s = "Fasting is required prior to dosing." if fast is True else ("Pre-dose fasting is NOT required." if fast is False else "Fasting guidance omitted.")
            doc = f"CLINICAL DOSING SHEET // {code}\nRoute: {route} | Dose: {mg} mg\n{inf_line}\nWashout Period: 14 days (distractor).\n{f_s}"
            labels = {
                "protocol_code": _label(code, doc=doc, evidence=code),
                "infusion_duration": _label(iso_d, doc=doc, evidence=ev_d) if d_stat == ValueStatus.PRESENT else _label(None, status=d_stat),
                "dosage_mg": _label(mg, doc=doc, evidence=str(mg), unit="mg"),
                "route_of_admin": _label(route, doc=doc, evidence=route),
                "fasting_required": _label(fast) if fast is not None else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="clinical_dosing_protocol",
                    document_text=doc,
                    fields=cd_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 3. commercial_lease_abstract (calendar years/months/days, relative notice offsets, nested object)
        cl_specs = {
            "lease_id": FieldSpec(name="lease_id", type=FieldType.TEXT, instructions="Commercial lease reference."),
            "commencement_date": FieldSpec(name="commencement_date", type=FieldType.DATE, instructions="Lease start date (YYYY-MM-DD)."),
            "lease_term": FieldSpec(
                name="lease_term",
                type=FieldType.DURATION,
                instructions="Primary calendar lease term in ISO 8601 format (e.g. P5Y, P18M).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Primary Term:", "Prazo Principal:"]}}},
            ),
            "renewal_notice_offset": FieldSpec(
                name="renewal_notice_offset",
                type=FieldType.DURATION,
                instructions="Advance notice interval required for lease renewal (ISO 8601 duration).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
            ),
            "monthly_rent_eur": FieldSpec(name="monthly_rent_eur", type=FieldType.NUMBER, unit="EUR", instructions="Base monthly rent in EUR."),
            "parties": FieldSpec(
                name="parties",
                type=FieldType.OBJECT,
                instructions="Landlord and tenant legal entity names.",
                properties={
                    "landlord": FieldSpec(name="landlord", type=FieldType.TEXT, instructions="Landlord name."),
                    "tenant": FieldSpec(name="tenant", type=FieldType.TEXT, instructions="Tenant name."),
                },
            ),
        }
        cl_cases = [
            ("cl1", "en", "LSE-2026-01", "01/05/2026", "2026-05-01", "Primary Term: 5 years.", "P5Y", "5 years", "Renewal notice due 90 days before expiry.", "P90D", "90 days", 12500, "Alameda Properties SA", "Vektor Labs Ltd"),
            ("cl2", "pt", "LSE-2026-02", "15/06/2026", "2026-06-15", "Prazo Principal: 36 meses.", "P36M", "36 meses", "Aviso de renovação com 60 dias de antecedência.", "P60D", "60 dias", 8400, "Tejo Imóveis Lda", "Solis Energia SA"),
            ("cl3", "en", "LSE-2026-03", "01/08/2026", "2026-08-01", "Primary Term: 2 years and 6 months.", "P2Y6M", "2 years and 6 months", "Tenant must notify within 4 weeks of option trigger.", "P4W", "4 weeks", 19200, "Crown Estates Plc", "Kestrel Robotics Inc"),
            ("cl4", "pt", "LSE-2026-04", "10/09/2026", "2026-09-10", "Prazo Principal: 18 meses.", "P18M", "18 meses", "Renovação automática sem prazo de aviso definido.", None, None, 5600, "Douro Holdings SA", "Brisa Logística Lda"),
            ("cl5", "en", "LSE-2026-05", "01/10/2026", "2026-10-01", "Primary Term: 10 years.", "P10Y", "10 years", "Notice of renewal due in 6 months prior to end.", "P6M", "6 months", 31000, "Meridian REIT", "Helios Bio AG"),
            ("cl6", "pt", "LSE-2026-06", "2026-11-01", "2026-11-01", "Prazo Principal: 3 anos.", "P3Y", "3 anos", "Aviso prévio de 30 dias.", "P30D", "30 dias", 7200, "Atlântico Fund", "Norte Tech Lda"),
            ("cl7", "en", "LSE-2026-07", "2026-12-01", "2026-12-01", "Primary Term: 12 months.", "P12M", "12 months", "Renewal notice required 45 days in advance.", "P45D", "45 days", 4950, "Civic Plaza LLC", "Boreal Design Co"),
            ("cl8", "en", "LSE-2026-08", "15/01/2027", "2027-01-15", "Primary Term: 4 years.", "P4Y", "4 years", "Renewal notice due 12 weeks prior.", "P12W", "12 weeks", 15800, "Harbor Trust", "Vertex Marine BV"),
        ]
        for rid, lang, lid, d_raw, d_iso, t_line, t_iso, t_ev, n_line, n_iso, n_ev, rent, ll, tn in cl_cases:
            doc = f"COMMERCIAL LEASE ABSTRACT {lid}\nCommencement: {d_raw} | Monthly Rent: EUR {rent}\nLandlord: {ll} | Tenant: {tn}\n{t_line}\n{n_line}"
            labels = {
                "lease_id": _label(lid, doc=doc, evidence=lid),
                "commencement_date": _label(d_iso, doc=doc, evidence=d_raw),
                "lease_term": _label(t_iso, doc=doc, evidence=t_ev),
                "renewal_notice_offset": _label(n_iso, doc=doc, evidence=n_ev) if n_iso else _label(None, status=ValueStatus.MISSING),
                "monthly_rent_eur": _label(rent, doc=doc, evidence=str(rent), unit="EUR"),
                "parties": _label({"landlord": ll, "tenant": tn}),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="commercial_lease_abstract",
                    document_text=doc,
                    fields=cl_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 4. hospital_shift_roster (elapsed hours/minutes, competing distractors, nested shift lead, semantic certifications)
        hs_specs = {
            "ward_name": FieldSpec(name="ward_name", type=FieldType.TEXT, instructions="Hospital ward or unit name."),
            "shift_duration": FieldSpec(
                name="shift_duration",
                type=FieldType.DURATION,
                instructions="Scheduled clinical shift length in ISO 8601 format (exclude break duration).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
            ),
            "shift_lead": FieldSpec(
                name="shift_lead",
                type=FieldType.OBJECT,
                instructions="Assigned charge nurse name and pager extension.",
                properties={
                    "name": FieldSpec(name="name", type=FieldType.TEXT, instructions="Charge nurse name."),
                    "pager": FieldSpec(name="pager", type=FieldType.TEXT, instructions="Numeric pager extension."),
                },
            ),
            "required_certifications": FieldSpec(name="required_certifications", type=FieldType.LIST, items="text", instructions="Required clinical certifications for this shift."),
            "overtime_authorized": FieldSpec(name="overtime_authorized", type=FieldType.BOOLEAN, instructions="True if overtime is authorized; false if explicitly not authorized."),
        }
        hs_cases = [
            ("hs1", "en", "ICU Ward 3B", "Shift length is 12 hours (includes 45 minutes meal break).", "PT12H", "12 hours", "Nina Park", "4412", ["ACLS", "CCRN"], True),
            ("hs2", "ko", "응급실 2구역", "근무 시간: 8시간 (휴게 30분 포함). 초과근무는 승인되지 않았습니다.", "PT8H", "8시간", "김지훈", "2209", ["BLS", "KTAS"], False),
            ("hs3", "en", "Cardiology 5A", "Shift length is 10 hours and 30 minutes (break 30 minutes). Overtime is not authorized.", "PT10H30M", "10 hours and 30 minutes", "Dr. Omar Said", "5104", ["ACLS"], False),
            ("hs4", "ko", "소아과 병동 4층", "근무 시간: 9시간 30분. 초과근무 승인됨.", "PT9H30M", "9시간 30분", "박서연", "3318", ["PALS", "BLS"], True),
            ("hs5", "en", "Oncology 2C", "Shift length is 8 hours. Overtime authorized for handoff.", "PT8H", "8 hours", "Rachel Lin", "2890", ["OCN", "BLS"], True),
            ("hs6", "en", "Trauma Bay 1", "Shift length is 12 hours. Overtime is explicitly prohibited.", "PT12H", "12 hours", "David Brooks", "1107", ["TNCC", "ACLS"], False),
            ("hs7", "ko", "중환자실 6B", "근무 시간: 12시간. 초과근무 승인.", "PT12H", "12시간", "이민수", "6601", ["CCRN", "ACLS"], True),
            ("hs8", "en", "Maternity 4D", "Shift length is 7.5 hours. Overtime authorized.", "PT7.5H", "7.5 hours", "Elena Vega", "4015", ["NRP", "BLS"], True),
        ]
        for rid, lang, ward, body, iso_d, ev_d, lead, pager, certs, ot in hs_cases:
            ot_en = "" if lang == "ko" else ""
            doc = f"HOSPITAL SHIFT ROSTER\nWard: {ward}\nCharge Nurse: {lead} | Pager: {pager}\nRequired Certifications: {', '.join(certs)}\n{body}{ot_en}"
            labels = {
                "ward_name": _label(ward, doc=doc, evidence=ward),
                "shift_duration": _label(iso_d, doc=doc, evidence=ev_d),
                "shift_lead": _label({"name": lead, "pager": pager}),
                "required_certifications": _label(certs, doc=doc, evidence=certs),
                "overtime_authorized": _label(ot),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="hospital_shift_roster",
                    document_text=doc,
                    fields=hs_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 5. hydroelectric_dam_inspection (numeric duration w/ whole-day floor rule, explicit-pattern gauges, ambiguity)
        hd_specs = {
            "dam_station": FieldSpec(name="dam_station", type=FieldType.TEXT, instructions="Hydroelectric dam station name."),
            "reservoir_level_m": FieldSpec(name="reservoir_level_m", type=FieldType.NUMBER, unit="m", instructions="Measured reservoir water elevation in meters."),
            "spillway_open_days": FieldSpec(
                name="spillway_open_days",
                type=FieldType.DURATION,
                unit="days",
                integer=True,
                instructions="Whole integer days the spillway remained open (floor fractional hours to whole days when expressed in hours; ambiguous if expressed in calendar months without anchor).",
                constraints={"duration_contract": {"version": "1.0", "representation": "numeric", "unit": "days", "integer": True, "rounding": "floor", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Spillway Open:", "Überlauf geöffnet:"]}}},
            ),
            "active_gauge_ids": FieldSpec(
                name="active_gauge_ids",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact gauge IDs matching PIEZ-[0-9]{3} in the Gauges Monitored line.",
                constraints={"explicit_pattern_list": {"version": "1.0", "exhaustive": True, "pattern": r"PIEZ-[0-9]{3}", "case_sensitive": True, "boundary": "unicode_word", "scope": {"type": "line_prefix", "prefixes": ["Gauges Monitored:"]}, "deduplicate": False, "ordered": True, "empty_behavior": "null"}},
            ),
            "structural_alert": FieldSpec(name="structural_alert", type=FieldType.ENUM, enum=["green", "amber", "red"], instructions="Dam structural alert level."),
        }
        hd_cases = [
            ("hd1", "en", "Kootenay Hydro 2", 412.6, "Spillway Open: 54 hours.", 2, "54 hours", ValueStatus.PRESENT, "Gauges Monitored: PIEZ-101, PIEZ-102", ["PIEZ-101", "PIEZ-102"], "green"),
            ("hd2", "de", "Kraftwerk Inn-Nord", 388.2, "Überlauf geöffnet: 3 Tage.", 3, "3 Tage", ValueStatus.PRESENT, "Gauges Monitored: PIEZ-201, PIEZ-202, PIEZ-201", ["PIEZ-201", "PIEZ-202", "PIEZ-201"], "amber"),
            ("hd3", "en", "Cedar Gorge Dam", 501.0, "Spillway Open: 0 hours.", 0, "0 hours", ValueStatus.PRESENT, "Gauges Monitored: PIEZ-305", ["PIEZ-305"], "green"),
            ("hd4", "de", "Talsperre Donau", 295.4, "Überlauf geöffnet: 78 Stunden.", 3, "78 Stunden", ValueStatus.PRESENT, "Gauges Monitored: PIEZ-410", ["PIEZ-410"], "amber"),
            ("hd5", "en", "Cascade Falls Unit 1", 620.8, "Spillway Open: 1 month.", None, None, ValueStatus.AMBIGUOUS, "Gauges Monitored: PIEZ-501, PIEZ-502", ["PIEZ-501", "PIEZ-502"], "red"),
            ("hd6", "de", "Speicherwerk Alpen", 740.1, "Überlauf geöffnet: 2 Wochen.", 14, "2 Wochen", ValueStatus.PRESENT, "Gauges Monitored: none", None, "green"),
            ("hd7", "en", "Blue Ridge Hydro", 310.5, "Spillway Open: 120 hours.", 5, "120 hours", ValueStatus.PRESENT, "Gauges Monitored: PIEZ-701, PIEZ-702, PIEZ-703", ["PIEZ-701", "PIEZ-702", "PIEZ-703"], "amber"),
            ("hd8", "en", "Silver Creek Dam", 455.9, "Spillway Open: not recorded.", None, None, ValueStatus.MISSING, "Gauges Monitored: PIEZ-801", ["PIEZ-801"], "green"),
        ]
        for rid, lang, dam, lvl, sp_line, days_v, ev_d, d_stat, g_line, gauges, alert in hd_cases:
            doc = f"HYDROELECTRIC INSPECTION REPORT\nStation: {dam} | Reservoir Elevation: {lvl} m | Alert: {alert}\n{sp_line}\n{g_line}\nDecommissioned: PIEZ-999."
            labels = {
                "dam_station": _label(dam, doc=doc, evidence=dam),
                "reservoir_level_m": _label(lvl, doc=doc, evidence=str(lvl), unit="m"),
                "spillway_open_days": _label(days_v, doc=doc, evidence=ev_d, unit="days") if d_stat == ValueStatus.PRESENT else _label(None, status=d_stat),
                "active_gauge_ids": _label(gauges, doc=doc, evidence=gauges) if gauges else _label(None, status=ValueStatus.MISSING),
                "structural_alert": _label(alert, doc=doc, evidence=alert),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="hydroelectric_dam_inspection",
                    document_text=doc,
                    fields=hd_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 6. patent_prosecution_docket (international dates, explicit-pattern patent codes, relative response window, semantic inventors)
        pp_specs = {
            "docket_number": FieldSpec(name="docket_number", type=FieldType.TEXT, instructions="Law firm patent docket reference."),
            "priority_date": FieldSpec(name="priority_date", type=FieldType.DATE, instructions="Earliest claimed priority date (YYYY-MM-DD)."),
            "cited_publications": FieldSpec(
                name="cited_publications",
                type=FieldType.LIST,
                items="text",
                ordered=True,
                instructions="All exact patent publication codes matching (?:US|EP|WO)-[0-9]{7}-[A-Z][0-9] in source order.",
                constraints={"explicit_pattern_list": {"version": "1.0", "exhaustive": True, "pattern": r"(?:US|EP|WO)-[0-9]{7}-[A-Z][0-9]", "case_sensitive": True, "boundary": "unicode_word", "deduplicate": False, "ordered": True, "empty_behavior": "null"}},
            ),
            "response_window": FieldSpec(
                name="response_window",
                type=FieldType.DURATION,
                instructions="Statutory office-action response window in ISO 8601 format.",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Response Window:", "Délai de réponse:"]}}},
            ),
            "inventors": FieldSpec(name="inventors", type=FieldType.LIST, items="text", instructions="List of named inventors."),
            "prosecution_stage": FieldSpec(name="prosecution_stage", type=FieldType.ENUM, enum=["examination", "allowed", "abandoned"], instructions="Current prosecution stage."),
            "filing_cutoff_time": FieldSpec(name="filing_cutoff_time", type=FieldType.TIME, instructions="Daily electronic filing cutoff time (HH:MM)."),
        }
        pp_cases = [
            ("pp1", "en", "DKT-8801", "14/03/2024", "2024-03-14", "Response Window: 3 months.", "P3M", "3 months", ["US-9812345-B2", "EP-3412009-A1"], ["Alice Chen", "Bruno Meyer"], "examination"),
            ("pp2", "fr", "DKT-8802", "22/05/2024", "2024-05-22", "Délai de réponse: 4 mois.", "P4M", "4 mois", ["EP-4011223-A1"], ["Claire Dupont"], "examination"),
            ("pp3", "en", "DKT-8803", "09/07/2023", "2023-07-09", "Response Window: 60 days.", "P60D", "60 days", ["WO-2023112-A1", "US-8877665-B1"], ["Raj Patel", "Lina Berg"], "allowed"),
            ("pp4", "fr", "DKT-8804", "11/11/2022", "2022-11-11", "Délai de réponse: 2 mois.", "P2M", "2 mois", None, ["Marc Laurent", "Sophie Blanc"], "abandoned"),
            ("pp5", "en", "DKT-8805", "03/01/2025", "2025-01-03", "Response Window: 90 days.", "P90D", "90 days", ["US-7766554-A1", "US-7766554-A1"], ["Tomoko Abe"], "examination"),
            ("pp6", "fr", "DKT-8806", "18/06/2024", "2024-06-18", "Délai de réponse: 6 semaines.", "P6W", "6 semaines", ["EP-5544332-B1", "WO-2024001-A2"], ["Luc Moreau"], "allowed"),
            ("pp7", "en", "DKT-8807", "2024-09-29", "2024-09-29", "Response Window: 30 days.", "P30D", "30 days", ["US-6655443-B2"], ["Hannah Cole", "Omar Farooq"], "examination"),
            ("pp8", "en", "DKT-8808", "2025-02-10", "2025-02-10", "Response Window: 2 weeks.", "P2W", "2 weeks", ["EP-6123456-A1"], ["Jonas Holm"], "allowed"),
        ]
        for rid, lang, dkt, d_raw, d_iso, r_line, iso_d, ev_d, pubs, invs, stg in pp_cases:
            pub_s = ", ".join(pubs) if pubs else "None cited (ignore invalid US-123-A1)."
            doc = f"PATENT PROSECUTION DOCKET {dkt}\nPriority Date: {d_raw} | Filing Cutoff: 17:00 | Stage: {stg}\nInventors: {', '.join(invs)}\nCited Prior Art: {pub_s}\n{r_line}"
            labels = {
                "docket_number": _label(dkt, doc=doc, evidence=dkt),
                "priority_date": _label(d_iso, doc=doc, evidence=d_raw),
                "cited_publications": _label(pubs, doc=doc, evidence=pubs) if pubs else _label(None, status=ValueStatus.MISSING),
                "response_window": _label(iso_d, doc=doc, evidence=ev_d),
                "inventors": _label(invs, doc=doc, evidence=invs),
                "prosecution_stage": _label(stg, doc=doc, evidence=stg),
                "filing_cutoff_time": _label("17:00", doc=doc, evidence="17:00"),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="patent_prosecution_docket",
                    document_text=doc,
                    fields=pp_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 7. wind_turbine_maintenance (nested object list w/ item association + elapsed repair duration + boolean lockout)
        wt_specs = {
            "turbine_id": FieldSpec(name="turbine_id", type=FieldType.TEXT, instructions="Wind turbine asset ID."),
            "service_date": FieldSpec(name="service_date", type=FieldType.DATE, instructions="Maintenance date (YYYY-MM-DD)."),
            "repair_duration": FieldSpec(
                name="repair_duration",
                type=FieldType.DURATION,
                instructions="Total elapsed repair duration (ISO 8601).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": True, "scope": {"type": "line_prefix", "prefixes": ["Repair Time:", "Tiempo de reparación:"]}}},
            ),
            "replaced_parts": FieldSpec(
                name="replaced_parts",
                type=FieldType.LIST,
                items={
                    "type": "object",
                    "properties": {
                        "part": {"type": "string"},
                        "qty": {"type": "integer"},
                    },
                    "required": ["part", "qty"],
                    "additionalProperties": False,
                },
                instructions="List of replaced parts with exact part name and integer quantity.",
            ),
            "lockout_tagout_verified": FieldSpec(name="lockout_tagout_verified", type=FieldType.BOOLEAN, instructions="True if LOTO safety lockout was verified; false if explicitly not verified."),
        }
        wt_cases = [
            ("wt1", "en", "WTG-14", "10/04/2026", "2026-04-10", "Repair Time: 3 hours and 45 minutes.", "PT3H45M", "3 hours and 45 minutes", [{"part": "Yaw Brake Pad", "qty": 4}, {"part": "Pitch Sensor", "qty": 1}], True),
            ("wt2", "es", "WTG-22", "19/05/2026", "2026-05-19", "Tiempo de reparación: 2 horas.", "PT2H", "2 horas", [{"part": "Filtro Aceite", "qty": 2}], True),
            ("wt3", "en", "WTG-08", "02/06/2026", "2026-06-02", "Repair Time: 50 minutes.", "PT50M", "50 minutes", [{"part": "Anemometer", "qty": 1}, {"part": "Fuse Link", "qty": 3}], False),
            ("wt4", "es", "WTG-31", "14/07/2026", "2026-07-14", "Tiempo de reparación: 4,5 horas.", "PT4.5H", "4,5 horas", [{"part": "Rodamiento Principal", "qty": 1}], True),
            ("wt5", "en", "WTG-19", "28/08/2026", "2026-08-28", "Repair Time: 1 hour.", "PT1H", "1 hour", [{"part": "Cooling Fan", "qty": 2}, {"part": "Relay Switch", "qty": 2}], True),
            ("wt6", "es", "WTG-40", "07/09/2026", "2026-09-07", "Tiempo de reparación: 90 minutos.", "PT90M", "90 minutos", [{"part": "Sensor Vibración", "qty": 3}], False),
            ("wt7", "en", "WTG-05", "2026-10-11", "2026-10-11", "Repair Time: 6 hours.", "PT6H", "6 hours", [{"part": "Gearbox Seal", "qty": 2}, {"part": "Hose Clamp", "qty": 6}], True),
            ("wt8", "en", "WTG-27", "2026-11-23", "2026-11-23", "Repair Time: 35 minutes.", "PT35M", "35 minutes", [{"part": "Slip Ring Brush", "qty": 4}], True),
        ]
        for rid, lang, tid, d_raw, d_iso, r_line, iso_d, ev_d, parts, loto in wt_cases:
            rows_md = "\n".join(f"| {p['part']} | {p['qty']} |" for p in parts)
            loto_s = "LOTO safety lockout verified." if loto else "LOTO safety lockout was NOT verified."
            doc = f"WIND TURBINE WORK ORDER {tid}\nService Date: {d_raw}\n{r_line}\nReplaced Parts:\n| Part | Qty |\n{rows_md}\n{loto_s}"
            labels = {
                "turbine_id": _label(tid, doc=doc, evidence=tid),
                "service_date": _label(d_iso, doc=doc, evidence=d_raw),
                "repair_duration": _label(iso_d, doc=doc, evidence=ev_d),
                "replaced_parts": _label(parts),
                "lockout_tagout_verified": _label(loto),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="wind_turbine_maintenance",
                    document_text=doc,
                    fields=wt_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

        # 8. university_ethics_approval (semantic review conditions + calendar approval duration + boolean consent waiver)
        ue_specs = {
            "irb_number": FieldSpec(name="irb_number", type=FieldType.TEXT, instructions="Institutional Review Board protocol ID."),
            "approval_date": FieldSpec(name="approval_date", type=FieldType.DATE, instructions="Approval date (YYYY-MM-DD)."),
            "approval_validity": FieldSpec(
                name="approval_validity",
                type=FieldType.DURATION,
                instructions="Duration of ethics approval validity (ISO 8601 calendar duration).",
                constraints={"duration_contract": {"version": "1.0", "representation": "iso8601", "exhaustive": False}},
            ),
            "consent_waiver_granted": FieldSpec(name="consent_waiver_granted", type=FieldType.BOOLEAN, instructions="True if informed consent waiver was granted; false if explicitly denied; null if unstated."),
            "review_type": FieldSpec(name="review_type", type=FieldType.ENUM, enum=["full_board", "expedited", "exempt"], instructions="Ethics review pathway."),
            "stipulations": FieldSpec(name="stipulations", type=FieldType.LIST, items="text", instructions="Semantic list of committee stipulations required prior to enrollment."),
        }
        ue_cases = [
            ("ue1", "en", "IRB-2026-011", "05/02/2026", "2026-02-05", "Approval valid for 1 year.", "P1Y", "1 year", True, "expedited", ["Encrypt survey IDs", "Delete audio files"]),
            ("ue2", "it", "CE-2026-022", "18/03/2026", "2026-03-18", "Validità approvazione: 18 mesi. Deroga al consenso negata.", "P18M", "18 mesi", False, "full_board", ["Modulo consenso bilingue"]),
            ("ue3", "en", "IRB-2026-033", "29/04/2026", "2026-04-29", "Approval valid for 2 years. Waiver of informed consent is NOT granted.", "P2Y", "2 years", False, "full_board", ["Annual safety report", "Independent monitor"]),
            ("ue4", "it", "CE-2026-044", "12/06/2026", "2026-06-12", "Validità approvazione: 6 mesi. Deroga al consenso approvata.", "P6M", "6 mesi", True, "exempt", None),
            ("ue5", "en", "IRB-2026-055", "2026-07-20", "2026-07-20", "Approval valid for 12 months. Consent waiver not requested or addressed.", "P12M", "12 months", None, "expedited", ["Anonymize zip codes"]),
            ("ue6", "it", "CE-2026-066", "04/09/2026", "2026-09-04", "Validità approvazione: 24 mesi. Deroga al consenso concessa.", "P24M", "24 mesi", True, "expedited", ["Pseudonimizzazione dati"]),
            ("ue7", "en", "IRB-2026-077", "15/10/2026", "2026-10-15", "Approval valid for 9 months. Informed consent waiver denied.", "P9M", "9 months", False, "full_board", ["Parental assent form", "Data retention cap"]),
            ("ue8", "en", "IRB-2026-088", "2026-11-30", "2026-11-30", "Validity period not specified in preliminary notice. Waiver granted.", None, None, True, "exempt", None),
        ]
        for rid, lang, irb, d_raw, d_iso, body, iso_d, ev_d, waiver, rtype, stips in ue_cases:
            st_s = "Stipulations: " + "; ".join(stips) if stips else "Stipulations: none."
            doc = f"UNIVERSITY ETHICS COMMITTEE DETERMINATION\nProtocol: {irb} | Approved: {d_raw} | Review Pathway: {rtype}\n{body}\n{st_s}"
            labels = {
                "irb_number": _label(irb, doc=doc, evidence=irb),
                "approval_date": _label(d_iso, doc=doc, evidence=d_raw),
                "approval_validity": _label(iso_d, doc=doc, evidence=ev_d) if iso_d else _label(None, status=ValueStatus.MISSING),
                "consent_waiver_granted": _label(waiver) if waiver is not None else _label(None, status=ValueStatus.MISSING),
                "review_type": _label(rtype, doc=doc, evidence=rtype),
                "stipulations": _label(stips, doc=doc, evidence=stips) if stips else _label(None, status=ValueStatus.MISSING),
            }
            records.append(
                _make_record(
                    rec_id=f"p13_conf_{rid}",
                    source_dataset="clairlet/p13-authored",
                    source_license="Apache-2.0",
                    schema_family="university_ethics_approval",
                    document_text=doc,
                    fields=ue_specs,
                    labels=labels,
                    split=split,
                    stratum="authored_fixture",
                    language=lang,
                )
            )

    return records


def generate_phase13_authored_split(split_name: str) -> list[CanonicalRecord]:
    """Generate all Phase 13 authored families for `search`, `calibration`, or `confirmation`."""
    if split_name == "search":
        return (
            _build_boolean_cf_family(prefix="p13s_av", schema_family="aviation_airworthiness_directive", split=SplitName.VALIDATION, domain_kind="aviation_ad")
            + _build_boolean_cf_family(prefix="p13s_bio", schema_family="biolab_reagent_assay", split=SplitName.VALIDATION, domain_kind="biolab_reagent")
            + _build_explicit_pattern_list_families("search")
            + _build_duration_and_general_families("search")
        )
    if split_name == "calibration":
        return (
            _build_boolean_cf_family(prefix="p13c_mc", schema_family="maritime_charter_party", split=SplitName.CALIBRATION, domain_kind="maritime_charter_cal")
            + _build_explicit_pattern_list_families("calibration")
            + _build_duration_and_general_families("calibration")
        )
    if split_name == "confirmation":
        return (
            _build_boolean_cf_family(prefix="p13f_hm", schema_family="hazmat_maritime_manifest", split=SplitName.VALIDATION, domain_kind="hazmat_maritime")
            + _build_boolean_cf_family(prefix="p13f_ct", schema_family="customs_tariff_ruling", split=SplitName.VALIDATION, domain_kind="customs_tariff")
            + _build_boolean_cf_family(prefix="p13f_is", schema_family="insurance_subrogation_claim", split=SplitName.VALIDATION, domain_kind="insurance_subrogation")
            + _build_explicit_pattern_list_families("confirmation")
            + _build_duration_and_general_families("confirmation")
        )
    raise ValueError(f"Unknown Phase 13 split: {split_name}")
