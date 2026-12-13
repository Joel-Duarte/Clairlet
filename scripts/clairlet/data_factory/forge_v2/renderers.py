"""Compositional document genre renderer library for Clairlet Forge v2.

Completely decoupled from semantic scenario programs so ANY of the 14 scenario
families can compose orthogonally with ANY of the 18 document genres/renderers
across all 5 verified languages (`en`, `pt`, `es`, `fr`, `de`).

Structural dimensions varied deterministically per document:
- Document genre layout (all 18 distinct genres)
- Section ordering (`canonical`, `amendments_first`, `chronological`, `notes_first`)
- Competing evidence placement (within-section permutation preserving ordered item lists)
- Sentence variant selection & prose/KV/tabular rendering style
- Verbosity (`compact`, `standard`, `detailed` with realistic genre context)
- Explicit vs role-anaphoric entity references
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from clairlet.data_factory.forge_v2.multilingual import (
    GENRE_HEADERS,
    LANG_PACKS,
    SECTION_TITLES,
    format_date_locale,
)
from clairlet.data_factory.forge_v2.world_state import FactAtom, ScenarioBundle

RENDERER_FAMILIES: tuple[str, ...] = (
    "email",
    "receipt",
    "invoice",
    "purchase_order",
    "booking_confirmation",
    "travel_itinerary",
    "contract",
    "administrative_document",
    "technical_spec",
    "medical_fictional_record",
    "operational_report",
    "support_conversation",
    "meeting_notes",
    "incident_report",
    "financial_table",
    "inventory_record",
    "plain_prose",
    "markdown_kv",
)

SECTION_ORDER_MODES: tuple[str, ...] = (
    "canonical",
    "amendments_first",
    "chronological",
    "summary_last",
)

CANONICAL_SECTIONS: tuple[str, ...] = (
    "header",
    "parties",
    "timeline",
    "items",
    "financials",
    "metrics",
    "clauses",
    "amendments",
    "notes",
)


@dataclass(frozen=True)
class RenderStyle:
    """Deterministic structural variation knobs for one rendered document."""

    section_order_mode: str
    verbosity: str  # "compact" | "standard" | "detailed"
    prefer_prose: bool
    shuffle_non_item_facts: bool
    use_role_alias: bool
    table_style: str  # "markdown" | "ascii" | "aligned"


@dataclass(frozen=True)
class RenderedDocument:
    """Output of rendering a `ScenarioBundle` into a specific document genre."""

    text: str
    renderer_family: str
    document_genre: str
    style: RenderStyle


def sample_render_style(rng: random.Random) -> RenderStyle:
    """Deterministically sample structural style variations."""
    return RenderStyle(
        section_order_mode=rng.choice(SECTION_ORDER_MODES),
        verbosity=rng.choice(["compact", "standard", "detailed"]),
        prefer_prose=rng.random() < 0.62,
        shuffle_non_item_facts=rng.random() < 0.65,
        use_role_alias=rng.random() < 0.45,
        table_style=rng.choice(["markdown", "ascii", "aligned"]),
    )


def _ordered_sections(facts: list[FactAtom], style: RenderStyle, rng: random.Random) -> list[tuple[str, list[FactAtom]]]:
    """Group `facts` by section and order sections/facts while preserving `"items"` order."""
    grouped: dict[str, list[FactAtom]] = defaultdict(list)
    for f in facts:
        grouped[f.section].append(f)

    if style.section_order_mode == "amendments_first":
        order = ("amendments", "header", "clauses", "timeline", "items", "financials", "metrics", "parties", "notes")
    elif style.section_order_mode == "chronological":
        order = ("header", "timeline", "parties", "metrics", "items", "financials", "clauses", "amendments", "notes")
    elif style.section_order_mode == "summary_last":
        order = ("parties", "items", "metrics", "timeline", "clauses", "amendments", "financials", "notes", "header")
    else:
        order = CANONICAL_SECTIONS

    result: list[tuple[str, list[FactAtom]]] = []
    seen: set[str] = set()
    for sec in order:
        if sec in grouped:
            bucket = list(grouped[sec])
            if style.shuffle_non_item_facts and sec != "items" and len(bucket) > 1:
                rng.shuffle(bucket)
            result.append((sec, bucket))
            seen.add(sec)
    for sec, bucket in grouped.items():
        if sec not in seen:
            result.append((sec, list(bucket)))
    return result


def _fact_prose(fact: FactAtom, rng: random.Random) -> str:
    return rng.choice(fact.prose_variants)


def _render_extra_table(rows: list[dict[str, str]], table_style: str) -> str:
    if not rows:
        return ""
    headers = list(rows[0].keys())
    if table_style == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
        return "\n".join(lines)
    if table_style == "ascii":
        widths = [max(len(h), *(len(str(r.get(h, ""))) for r in rows)) for h in headers]
        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        lines = [sep, "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)) + " |", sep]
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(h, "")).ljust(w) for h, w in zip(headers, widths, strict=True)) + " |")
        lines.append(sep)
        return "\n".join(lines)
    # aligned
    lines = ["  ".join(headers), "-" * 58]
    for r in rows:
        lines.append("  |  ".join(str(r.get(h, "")) for h in headers))
    return "\n".join(lines)


def _contextual_footer(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    if style.verbosity == "compact":
        return ""
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    extra_lines = [
        f"{lp.doc_id_label}: {bundle.doc_code} | {lp.site_label}: {w.primary_org.site}",
    ]
    if style.verbosity == "detailed":
        arch_id = f"ARC-{rng.randint(1000, 9999)}"
        extra_lines.append(
            f"{lp.buyer_label}: {w.primary_org.name} ({w.primary_org.reg_code}) | "
            f"{lp.vendor_label}: {w.counterparty_org.name} | File: {arch_id}"
        )
    return "\n".join(extra_lines)


def _render_email(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    sender = w.people[4]
    recipient = w.people[0]
    cc_person = w.people[1]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    subj = f"{GENRE_HEADERS['email'][lang]} [{bundle.doc_code}] — {bundle.title_hint}"

    lines = [
        f"From: {sender.full_name} <{sender.fake_email}>",
        f"To: {recipient.full_name} <{recipient.fake_email}>",
        f"Cc: {cc_person.full_name} <{cc_person.fake_email}>",
        f"Date: {s_date}",
        f"Subject: {subj}",
        "",
        lp.greeting,
        "",
    ]
    sections = _ordered_sections(bundle.facts, style, rng)
    for sec, bucket in sections:
        if sec == "amendments":
            lines.append(f"--- {SECTION_TITLES[sec][lang].upper()} ---")
        for f in bucket:
            if style.prefer_prose or sec in ("amendments", "clauses"):
                lines.append(_fact_prose(f, rng))
            else:
                lines.append(f"- {f.key_label}: {f.value_surface}")
        lines.append("")
    if bundle.extra_table_rows:
        lines.append(_render_extra_table(bundle.extra_table_rows, style.table_style))
        lines.append("")
    lines.extend([lp.closing, sender.full_name, f"{sender.role_label}, {w.primary_org.name}"])
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.extend(["", "---", footer])
    return "\n".join(lines)


def _render_receipt(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        "=" * 46,
        f"  {w.counterparty_org.name.upper()}",
        f"  {GENRE_HEADERS['receipt'][lang]} #{bundle.doc_code}",
        f"  {w.counterparty_org.site} | {s_date}",
        "=" * 46,
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"[{SECTION_TITLES[sec][lang]}]")
        for f in bucket:
            if f.role in ("superseded", "superseding", "exception", "ambiguous_conflict") or style.prefer_prose:
                lines.append(f"* {_fact_prose(f, rng)}")
            else:
                lines.append(f"{f.key_label}: {f.value_surface}")
        lines.append("-" * 46)
    if bundle.extra_table_rows:
        lines.append(_render_extra_table(bundle.extra_table_rows, "aligned"))
        lines.append("-" * 46)
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_invoice(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"{GENRE_HEADERS['invoice'][lang]}  |  #{bundle.doc_code}",
        f"{lp.vendor_label}: {w.counterparty_org.name} ({w.counterparty_org.reg_code})",
        f"{lp.buyer_label}: {w.primary_org.name} ({w.primary_org.reg_code})",
        f"{lp.ref_date_label}: {s_date}  |  Currency: {w.currency}",
        "=" * 64,
    ]
    if bundle.extra_table_rows:
        lines.append(_render_extra_table(bundle.extra_table_rows, style.table_style))
        lines.append("")
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"{SECTION_TITLES[sec][lang].upper()}:")
        for f in bucket:
            if style.prefer_prose or sec in ("clauses", "amendments", "notes"):
                lines.append(f"  {_fact_prose(f, rng)}")
            else:
                lines.append(f"  {f.key_label}: {f.value_surface}")
        lines.append("")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_purchase_order(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    alias_note = ' (hereinafter "Buyer")' if style.use_role_alias and lang == "en" else ""
    lines = [
        f"*** {GENRE_HEADERS['purchase_order'][lang]} {bundle.doc_code} ***",
        f"PO Date: {s_date} | Ship To: {w.primary_org.site}",
        f"{lp.buyer_label}: {w.primary_org.name}{alias_note}",
        f"{lp.vendor_label}: {w.counterparty_org.name}",
        "-" * 60,
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f">> {SECTION_TITLES[sec][lang]}")
        for f in bucket:
            lines.append(f"  - {f.key_label}: {f.value_surface}" if not style.prefer_prose else f"  - {_fact_prose(f, rng)}")
    if bundle.extra_table_rows:
        lines.extend(["", _render_extra_table(bundle.extra_table_rows, style.table_style)])
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.extend(["", footer])
    return "\n".join(lines)


def _render_booking_or_itinerary(bundle: ScenarioBundle, genre: str, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"=== {GENRE_HEADERS[genre][lang]} ({bundle.doc_code}) ===",
        f"Issued: {s_date} | Coordinator: {w.people[4].full_name} | Hub: {w.primary_org.site}",
        "",
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"[{SECTION_TITLES[sec][lang].upper()}]")
        for f in bucket:
            if genre == "travel_itinerary":
                lines.append(f"  * {_fact_prose(f, rng)}")
            else:
                lines.append(f"  {f.key_label} :: {f.value_surface}" if not style.prefer_prose else f"  {_fact_prose(f, rng)}")
        lines.append("")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_contract(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"{GENRE_HEADERS['contract'][lang]} — {bundle.doc_code}",
        f"{lp.ref_date_label}: {s_date}",
        f"Parties: {w.primary_org.name} ({w.primary_org.reg_code}) & {w.counterparty_org.name} ({w.counterparty_org.reg_code}).",
        "",
    ]
    art_num = 1
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"{lp.article_word} {art_num}. {SECTION_TITLES[sec][lang]}")
        for sub_idx, f in enumerate(bucket, start=1):
            lines.append(f"  {art_num}.{sub_idx} {_fact_prose(f, rng)}")
        lines.append("")
        art_num += 1
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_administrative_or_spec(bundle: ScenarioBundle, genre: str, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"[{GENRE_HEADERS[genre][lang]}] {bundle.doc_code} | Rev. {rng.randint(1, 5)}.0",
        f"{lp.ref_date_label}: {s_date} | {lp.site_label}: {w.primary_org.site}",
        "=" * 62,
    ]
    for idx, (sec, bucket) in enumerate(_ordered_sections(bundle.facts, style, rng), start=1):
        lines.append(f"{idx}. {SECTION_TITLES[sec][lang]}")
        for f in bucket:
            if genre == "technical_spec" and not style.prefer_prose:
                lines.append(f"   [{f.key_label}] = {f.value_surface}")
            else:
                lines.append(f"   - {_fact_prose(f, rng)}")
        lines.append("")
    if bundle.extra_table_rows:
        lines.append(_render_extra_table(bundle.extra_table_rows, style.table_style))
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.extend(["", footer])
    return "\n".join(lines)


def _render_medical_fictional(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"*** {GENRE_HEADERS['medical_fictional_record'][lang]} (SYNTHETIC / NON-PII) ***",
        f"Case Ref: {bundle.doc_code} | Facility: {w.primary_org.site} | Date: {s_date}",
        "-" * 60,
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"{SECTION_TITLES[sec][lang].upper()}:")
        for f in bucket:
            lines.append(f"  {_fact_prose(f, rng)}" if style.prefer_prose else f"  {f.key_label}: {f.value_surface}")
        lines.append("")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_support_conversation(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    speakers = [
        f"{lp.customer_label} ({w.people[0].full_name})",
        f"{lp.agent_label} ({w.people[4].full_name})",
        f"{lp.supervisor_label} ({w.people[1].full_name})",
    ]
    lines = [
        f"{GENRE_HEADERS['support_conversation'][lang]} — Ticket {bundle.doc_code}",
        f"Account: {w.primary_org.name} | Reference: {w.reference_date.isoformat()}",
        "-" * 58,
    ]
    base_min = rng.randint(540, 840)
    turn = 0
    for _sec, bucket in _ordered_sections(bundle.facts, style, rng):
        for f in bucket:
            hh, mm = divmod((base_min + turn * rng.randint(2, 6)) % 1440, 60)
            spk = speakers[2] if f.role == "superseding" else speakers[turn % 2]
            lines.append(f"[{hh:02d}:{mm:02d}] {spk}: {_fact_prose(f, rng)}")
            turn += 1
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.extend(["-" * 58, footer])
    return "\n".join(lines)


def _render_meeting_or_incident(bundle: ScenarioBundle, genre: str, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    attendees = ", ".join(p.full_name for p in w.people[:3])
    lines = [
        f"{GENRE_HEADERS[genre][lang]}: {bundle.doc_code}",
        f"{lp.ref_date_label}: {s_date} | {lp.site_label}: {w.primary_org.site}",
        f"{lp.attendees_label}: {attendees}",
        "=" * 60,
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"## {SECTION_TITLES[sec][lang]}")
        for f in bucket:
            if genre == "incident_report":
                lines.append(f"  [LOG] {_fact_prose(f, rng)}")
            else:
                lines.append(f"  * {f.key_label}: {_fact_prose(f, rng)}")
        lines.append("")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_financial_table_or_inventory(bundle: ScenarioBundle, genre: str, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"{GENRE_HEADERS[genre][lang]} [{bundle.doc_code}] — {w.primary_org.name} ({s_date})",
        "",
    ]
    rows: list[dict[str, str]] = []
    narrative_notes: list[str] = []
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        for f in bucket:
            rows.append(
                {
                    "Section": SECTION_TITLES[sec][lang],
                    "Field": f.key_label,
                    "Recorded Entry": f.value_surface,
                }
            )
            if f.role in ("superseded", "superseding", "exception", "ambiguous_conflict"):
                narrative_notes.append(_fact_prose(f, rng))
    lines.append(_render_extra_table(rows, style.table_style))
    if bundle.extra_table_rows:
        lines.extend(["", _render_extra_table(bundle.extra_table_rows, style.table_style)])
    if narrative_notes:
        lines.extend(["", "NOTES:"])
        for n in narrative_notes:
            lines.append(f"  * {n}")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.extend(["", footer])
    return "\n".join(lines)


def _render_operational_report(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"{GENRE_HEADERS['operational_report'][lang]} — {bundle.doc_code}",
        f"Prepared by: {w.people[4].full_name} ({w.primary_org.name}) | Date: {s_date}",
        "-" * 64,
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"{SECTION_TITLES[sec][lang].upper()}")
        para = " ".join(_fact_prose(f, rng) for f in bucket)
        lines.append(para)
        lines.append("")
    if bundle.extra_table_rows:
        lines.append(_render_extra_table(bundle.extra_table_rows, style.table_style))
        lines.append("")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(footer)
    return "\n".join(lines)


def _render_plain_prose(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    """Pure continuous narrative paragraphs with zero tables or key-value bullet lists."""
    w = bundle.world
    lang = w.language
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    opener = (
        f"{GENRE_HEADERS['plain_prose'][lang]} {bundle.doc_code} ({s_date}), "
        f"{w.primary_org.name} / {w.counterparty_org.name} ({w.primary_org.site})."
    )
    paragraphs = [opener]
    for _sec, bucket in _ordered_sections(bundle.facts, style, rng):
        sentences = [_fact_prose(f, rng) for f in bucket]
        paragraphs.append(" ".join(sentences))
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        paragraphs.append(footer)
    return "\n\n".join(paragraphs)


def _render_markdown_kv(bundle: ScenarioBundle, style: RenderStyle, rng: random.Random) -> str:
    w = bundle.world
    lang = w.language
    lp = LANG_PACKS[lang]
    s_date = format_date_locale(w.reference_date, lang, rng.randint(0, 4))
    lines = [
        f"# {GENRE_HEADERS['markdown_kv'][lang]} `{bundle.doc_code}`",
        "",
        f"- **{lp.ref_date_label}:** {s_date}",
        f"- **{lp.buyer_label}:** {w.primary_org.name}",
        f"- **{lp.vendor_label}:** {w.counterparty_org.name}",
        "",
    ]
    for sec, bucket in _ordered_sections(bundle.facts, style, rng):
        lines.append(f"## {SECTION_TITLES[sec][lang]}")
        for f in bucket:
            if f.role in ("superseding", "exception", "ambiguous_conflict"):
                lines.append(f"> **Note ({f.key_label}):** {_fact_prose(f, rng)}")
            elif style.prefer_prose:
                lines.append(f"- **{f.key_label}:** {_fact_prose(f, rng)}")
            else:
                lines.append(f"- **{f.key_label}:** {f.value_surface}")
        lines.append("")
    if bundle.extra_table_rows:
        lines.append(_render_extra_table(bundle.extra_table_rows, "markdown"))
        lines.append("")
    footer = _contextual_footer(bundle, style, rng)
    if footer:
        lines.append(f"_{footer}_")
    return "\n".join(lines)


def render_bundle(
    bundle: ScenarioBundle,
    renderer_family: str,
    rng: random.Random,
    *,
    style: RenderStyle | None = None,
) -> RenderedDocument:
    """Orthogonally render any `ScenarioBundle` using any of the 18 genre renderers."""
    if renderer_family not in RENDERER_FAMILIES:
        raise ValueError(f"Unknown renderer_family: {renderer_family!r}")
    eff_style = style or sample_render_style(rng)

    if renderer_family == "email":
        text = _render_email(bundle, eff_style, rng)
    elif renderer_family == "receipt":
        text = _render_receipt(bundle, eff_style, rng)
    elif renderer_family == "invoice":
        text = _render_invoice(bundle, eff_style, rng)
    elif renderer_family == "purchase_order":
        text = _render_purchase_order(bundle, eff_style, rng)
    elif renderer_family in ("booking_confirmation", "travel_itinerary"):
        text = _render_booking_or_itinerary(bundle, renderer_family, eff_style, rng)
    elif renderer_family == "contract":
        text = _render_contract(bundle, eff_style, rng)
    elif renderer_family in ("administrative_document", "technical_spec"):
        text = _render_administrative_or_spec(bundle, renderer_family, eff_style, rng)
    elif renderer_family == "medical_fictional_record":
        text = _render_medical_fictional(bundle, eff_style, rng)
    elif renderer_family == "operational_report":
        text = _render_operational_report(bundle, eff_style, rng)
    elif renderer_family == "support_conversation":
        text = _render_support_conversation(bundle, eff_style, rng)
    elif renderer_family in ("meeting_notes", "incident_report"):
        text = _render_meeting_or_incident(bundle, renderer_family, eff_style, rng)
    elif renderer_family in ("financial_table", "inventory_record"):
        text = _render_financial_table_or_inventory(bundle, renderer_family, eff_style, rng)
    elif renderer_family == "plain_prose":
        text = _render_plain_prose(bundle, eff_style, rng)
    elif renderer_family == "markdown_kv":
        text = _render_markdown_kv(bundle, eff_style, rng)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unhandled renderer_family: {renderer_family!r}")

    return RenderedDocument(
        text=text,
        renderer_family=renderer_family,
        document_genre=renderer_family,
        style=eff_style,
    )


def style_to_dict(style: RenderStyle) -> dict[str, Any]:
    return {
        "section_order_mode": style.section_order_mode,
        "verbosity": style.verbosity,
        "prefer_prose": style.prefer_prose,
        "shuffle_non_item_facts": style.shuffle_non_item_facts,
        "use_role_alias": style.use_role_alias,
        "table_style": style.table_style,
    }
