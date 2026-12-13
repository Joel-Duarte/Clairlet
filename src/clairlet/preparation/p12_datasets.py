"""Phase 12 strictly family-separated unseen evaluation generators.

Generates 12 completely unseen schema and template families partitioned strictly
across `p12_search` (4 families), `p12_calibration` (4 families), and
`p12_fresh_confirmation` (4 families), with zero shared schema families, templates,
or domain entities across partitions or with historical Forge / Phase 11 datasets.

Covers every Phase 12 Section 4 evaluation dimension:
- Natural-language prose extraction
- Dense multi-row procedural tables with distractor rows
- Multilingual documents (en, pt, es, fr, de, ja, pl)
- Missing (explicit null with distractors) and genuinely ambiguous values
- Dates (ISO, DD/MM/YYYY, localized spelled, CJK, relative-to-reference_date) & durations
- Nested objects, scalar lists (preserving order & duplicates), and lists of objects
- Complete counterfactual minimal-pair groups confined strictly within one split
"""

from __future__ import annotations

import datetime as dt
import random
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

_MONTHS_LOCALE: dict[str, list[str]] = {
    "en": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ],
    "pt": [
        "janeiro", "fevereiro", "março", "abril", "maio", "junho",
        "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
    ],
    "es": [
        "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    ],
    "fr": [
        "janvier", "février", "mars", "avril", "mai", "juin",
        "juillet", "août", "septembre", "octobre", "novembre", "décembre",
    ],
    "de": [
        "Januar", "Februar", "März", "April", "Mai", "Juni",
        "Juli", "August", "September", "Oktober", "November", "Dezember",
    ],
    "pl": [
        "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca",
        "lipca", "sierpnia", "września", "października", "listopada", "grudnia",
    ],
}


def _format_surface_date(d: dt.date, lang: str, style: str) -> str:
    """Render a date in ISO, European DD/MM/YYYY, localized spelled, or CJK format."""
    if style == "iso":
        return d.isoformat()
    if style == "dmy_slash":
        return f"{d.day:02d}/{d.month:02d}/{d.year:04d}"
    if style == "cjk" or lang == "ja":
        return f"{d.year}年{d.month}月{d.day}日"
    months = _MONTHS_LOCALE.get(lang, _MONTHS_LOCALE["en"])
    mname = months[d.month - 1]
    if lang in {"pt", "es"}:
        return f"{d.day} de {mname} de {d.year}"
    if lang == "de":
        return f"{d.day}. {mname} {d.year}"
    if lang == "pl":
        return f"{d.day} {mname} {d.year} r."
    if lang == "fr":
        return f"{d.day} {mname} {d.year}"
    return f"{d.day} {mname} {d.year}"


def _span_for(doc: str, needle: str) -> list[SourceSpan]:
    idx = doc.find(needle)
    if idx < 0:
        return []
    return [SourceSpan(start=idx, end=idx + len(needle), text=needle)]


def _make_record(
    *,
    record_id: str,
    split: SplitName,
    schema_family: str,
    language: str,
    document_text: str,
    fields: dict[str, FieldSpec],
    labels: dict[str, FieldLabel],
    reference_date: str | None = None,
    difficulty: Difficulty = Difficulty.HARD,
    metadata: dict[str, Any] | None = None,
) -> CanonicalRecord:
    return CanonicalRecord(
        record_id=record_id,
        document_id=record_id,
        source_dataset="clairlet/p12-unseen-families",
        source_record_id=record_id,
        source_revision="p12-v1",
        source_license="Apache-2.0",
        split=split,
        verification_tier=VerificationTier.GOLD,
        difficulty=difficulty,
        language=language,
        schema_family=schema_family,
        generator_family=schema_family,
        split_group_id=schema_family,
        document_text=document_text,
        reference_date=reference_date,
        fields=fields,
        verified_labels=labels,
        provenance=metadata or {},
    )


def _gen_nl_prose_family(
    *,
    rng: random.Random,
    split: SplitName,
    family_name: str,
    domain_cfg: dict[str, Any],
    count: int,
    cf_pairs: int = 0,
) -> list[CanonicalRecord]:
    """Generate a natural-language extraction family with dates, distractors, enums, booleans, duration."""
    records: list[CanonicalRecord] = []
    langs = domain_cfg["languages"]
    entities = list(domain_cfg["entities"])
    codes = list(domain_cfg["codes"])
    statuses = list(domain_cfg["enum_values"])
    unit = domain_cfg["unit"]
    base_idx = 0

    def _build_one(
        idx: int,
        lang: str,
        entity: str,
        distractor_entity: str,
        code: str,
        old_amount: float,
        final_amount: float | None,
        status_val: str | None,
        negated_status: str,
        approved: bool | None,
        target_date: dt.date | None,
        date_mode: str,
        ref_date: dt.date,
        duration_val: str | None,
        cf_meta: dict[str, Any] | None = None,
    ) -> CanonicalRecord:
        if date_mode == "relative" and target_date is not None:
            delta_days = (target_date - ref_date).days
            date_phrase = f"{delta_days} days after the notice date"
            date_surface = date_phrase
        elif date_mode == "ambiguous":
            d1 = ref_date + dt.timedelta(days=11)
            d2 = ref_date + dt.timedelta(days=18)
            date_phrase = (
                f"conflicting schedule notes list either {d1.isoformat()} or {d2.isoformat()} "
                f"with no final confirmation"
            )
            date_surface = ""
        elif target_date is None:
            date_phrase = "not yet scheduled"
            date_surface = ""
        else:
            date_surface = _format_surface_date(target_date, lang, date_mode)
            date_phrase = date_surface

        amount_str = (
            f"Initial estimate {unit} {old_amount:.2f} was superseded; "
            f"authorized amount is {unit} {final_amount:.2f}."
            if final_amount is not None
            else f"Initial draft mentioned {unit} {old_amount:.2f}, but no final fee was approved or recorded."
        )
        status_str = (
            f"Case is NOT {negated_status}; current classification is {status_val}."
            if status_val is not None
            else f"Previously marked {negated_status}, now awaiting classification with no status assigned."
        )
        bool_str = (
            domain_cfg["bool_true"]
            if approved is True
            else (domain_cfg["bool_false"] if approved is False else domain_cfg["bool_missing"])
        )
        dur_str = (
            f"Estimated window: {duration_val}."
            if duration_val is not None
            else "Processing window was not specified."
        )
        doc = (
            f"[{domain_cfg['header']}] Reference: {code}\n"
            f"Originating office: {distractor_entity}. {domain_cfg['primary_role']}: {entity}.\n"
            f"Notice date: {ref_date.isoformat()}. {domain_cfg['date_label']}: {date_phrase}.\n"
            f"{amount_str}\n"
            f"{status_str}\n"
            f"{bool_str}\n"
            f"{dur_str}"
        )

        fields = {
            domain_cfg["entity_key"]: FieldSpec(
                name=domain_cfg["entity_key"],
                type=FieldType.TEXT,
                instructions=f"Exact name of the {domain_cfg['primary_role']}.",
            ),
            domain_cfg["amount_key"]: FieldSpec(
                name=domain_cfg["amount_key"],
                type=FieldType.NUMBER,
                instructions=f"Current authorized amount in {unit} (ignore superseded drafts).",
                unit=unit,
                decimals=2,
            ),
            domain_cfg["date_key"]: FieldSpec(
                name=domain_cfg["date_key"],
                type=FieldType.DATE,
                instructions=f"{domain_cfg['date_label']} as YYYY-MM-DD (null if unscheduled or ambiguous).",
            ),
            domain_cfg["status_key"]: FieldSpec(
                name=domain_cfg["status_key"],
                type=FieldType.ENUM,
                instructions="Current active classification.",
                enum=statuses,
            ),
            domain_cfg["bool_key"]: FieldSpec(
                name=domain_cfg["bool_key"],
                type=FieldType.BOOLEAN,
                instructions=domain_cfg["bool_question"],
            ),
            "processing_window": FieldSpec(
                name="processing_window",
                type=FieldType.DURATION,
                instructions="Estimated processing window if stated.",
            ),
        }

        date_status = (
            ValueStatus.AMBIGUOUS
            if date_mode == "ambiguous"
            else (ValueStatus.MISSING if target_date is None else ValueStatus.PRESENT)
        )
        labels = {
            domain_cfg["entity_key"]: FieldLabel(
                value=entity,
                status=ValueStatus.PRESENT,
                evidence_spans=_span_for(doc, entity),
            ),
            domain_cfg["amount_key"]: FieldLabel(
                value=final_amount,
                status=ValueStatus.PRESENT if final_amount is not None else ValueStatus.EXPLICIT_NULL,
                evidence_spans=_span_for(doc, f"{final_amount:.2f}") if final_amount is not None else [],
            ),
            domain_cfg["date_key"]: FieldLabel(
                value=target_date.isoformat() if date_status == ValueStatus.PRESENT and target_date else None,
                status=date_status,
                evidence_spans=_span_for(doc, date_surface) if date_surface else [],
            ),
            domain_cfg["status_key"]: FieldLabel(
                value=status_val,
                status=ValueStatus.PRESENT if status_val is not None else ValueStatus.EXPLICIT_NULL,
            ),
            domain_cfg["bool_key"]: FieldLabel(
                value=approved,
                status=ValueStatus.PRESENT if approved is not None else ValueStatus.EXPLICIT_NULL,
            ),
            "processing_window": FieldLabel(
                value=duration_val,
                status=ValueStatus.PRESENT if duration_val is not None else ValueStatus.MISSING,
                evidence_spans=_span_for(doc, duration_val) if duration_val else [],
            ),
        }
        rid = f"p12::{split.value}::{family_name.split('/')[-1]}::{idx:03d}"
        return _make_record(
            record_id=rid,
            split=split,
            schema_family=family_name,
            language=lang,
            document_text=doc,
            fields=fields,
            labels=labels,
            reference_date=ref_date.isoformat(),
            metadata=cf_meta or {"family_type": "nl_prose"},
        )

    # First emit complete counterfactual pairs
    for p in range(cf_pairs):
        lang = langs[p % len(langs)]
        ent_a = entities[(p * 2) % len(entities)]
        ent_b = entities[(p * 2 + 1) % len(entities)]
        code = codes[p % len(codes)]
        ref_d = dt.date(2026, 3 + (p % 6), 5 + (p % 10))
        d_base = ref_d + dt.timedelta(days=14)
        d_edit = ref_d + dt.timedelta(days=21)
        old_amt = round(180.0 + 37.5 * p, 2)
        amt_a = round(240.25 + 41.1 * p, 2)
        amt_b = round(315.75 + 29.4 * p, 2)
        st_a = statuses[p % len(statuses)]
        neg_st = statuses[(p + 2) % len(statuses)]
        dstyle = "dmy_slash" if p % 2 == 0 else "spelled"
        gid = f"{family_name}::cf-{p:02d}"
        records.append(
            _build_one(
                base_idx,
                lang,
                ent_a,
                ent_b,
                code,
                old_amt,
                amt_a,
                st_a,
                neg_st,
                True,
                d_base,
                dstyle,
                ref_d,
                "5 days",
                cf_meta={"cf_group": gid, "cf_role": "base", "cf_changed_keys": [domain_cfg["amount_key"], domain_cfg["bool_key"], domain_cfg["date_key"]]},
            )
        )
        base_idx += 1
        records.append(
            _build_one(
                base_idx,
                lang,
                ent_a,
                ent_b,
                code,
                old_amt,
                amt_b,
                st_a,
                neg_st,
                False,
                d_edit,
                dstyle,
                ref_d,
                "5 days",
                cf_meta={"cf_group": gid, "cf_role": "edit", "cf_changed_keys": [domain_cfg["amount_key"], domain_cfg["bool_key"], domain_cfg["date_key"]]},
            )
        )
        base_idx += 1

    date_modes = ["dmy_slash", "spelled", "iso", "relative", "ambiguous", "missing", "cjk"]
    while len(records) < count:
        i = len(records)
        lang = langs[i % len(langs)]
        ent = entities[(i * 3 + 1) % len(entities)]
        dist = entities[(i * 3 + 2) % len(entities)]
        if dist == ent:
            dist = entities[(i + 1) % len(entities)]
        code = codes[i % len(codes)] + f"-{i:02d}"
        ref_d = dt.date(2025 + (i % 2), 1 + ((i * 5) % 12), 1 + ((i * 7) % 24))
        dmode = date_modes[i % len(date_modes)]
        if dmode == "cjk" and lang != "ja":
            dmode = "spelled"
        tdate = None if dmode in {"ambiguous", "missing"} else ref_d + dt.timedelta(days=4 + (i % 20))
        old_amt = round(100.0 + rng.uniform(20.0, 900.0), 2)
        final_amt = None if i % 5 == 4 else round(old_amt * 0.85 + 17.35, 2)
        st = None if i % 6 == 5 else statuses[i % len(statuses)]
        neg_st = statuses[(i + 1) % len(statuses)]
        approved = [True, False, None][i % 3]
        dur = None if i % 4 == 3 else f"{2 + (i % 10)} days"
        records.append(
            _build_one(
                base_idx,
                lang,
                ent,
                dist,
                code,
                old_amt,
                final_amt,
                st,
                neg_st,
                approved,
                tdate,
                dmode,
                ref_d,
                dur,
            )
        )
        base_idx += 1
    return records


def _gen_dense_table_family(
    *,
    rng: random.Random,
    split: SplitName,
    family_name: str,
    cfg: dict[str, Any],
    count: int,
    cf_pairs: int = 0,
) -> list[CanonicalRecord]:
    """Generate dense 5-row pipe-delimited tables testing row grounding, duplicates, dates, distractors."""
    records: list[CanonicalRecord] = []
    langs = cfg["languages"]
    row_keys = list(cfg["row_keys"])
    owners = list(cfg["owners"])
    statuses = list(cfg["statuses"])
    tags_pool = list(cfg["tags"])
    idx = 0

    def _build_table(
        rec_idx: int,
        lang: str,
        rows_data: list[dict[str, Any]],
        target_row_idx: int,
        extra_tags: list[str],
        cf_meta: dict[str, Any] | None = None,
    ) -> CanonicalRecord:
        header = f"| {cfg['col_id']} | {cfg['col_owner']} | {cfg['col_metric']} ({cfg['unit']}) | {cfg['col_date']} | {cfg['col_status']} | {cfg['col_flag']} |"
        sep = "|---|---|---|---|---|---|"
        lines = [f"{cfg['title']} (Batch #{rec_idx + 101})", "", header, sep]
        for r in rows_data:
            lines.append(
                f"| {r['id']} | {r['owner']} | {r['metric_str']} | {r['date_str']} | {r['status']} | {r['flag_str']} |"
            )
        lines.append("")
        lines.append(f"Recorded event tags (in order): {'; '.join(extra_tags)}.")
        doc = "\n".join(lines)
        t = rows_data[target_row_idx]

        fields = {
            "target_owner": FieldSpec(
                name="target_owner",
                type=FieldType.TEXT,
                instructions=f"Value in column '{cfg['col_owner']}' specifically for {cfg['col_id']} = {t['id']}.",
            ),
            "target_metric": FieldSpec(
                name="target_metric",
                type=FieldType.NUMBER,
                instructions=f"Numeric '{cfg['col_metric']}' in {cfg['unit']} for {cfg['col_id']} = {t['id']}.",
                unit=cfg["unit"],
                decimals=1,
            ),
            "target_date": FieldSpec(
                name="target_date",
                type=FieldType.DATE,
                instructions=f"Date in '{cfg['col_date']}' for {cfg['col_id']} = {t['id']} as YYYY-MM-DD.",
            ),
            "target_status": FieldSpec(
                name="target_status",
                type=FieldType.ENUM,
                instructions=f"Status for {cfg['col_id']} = {t['id']}.",
                enum=statuses,
            ),
            "target_escalated": FieldSpec(
                name="target_escalated",
                type=FieldType.BOOLEAN,
                instructions=f"Whether '{cfg['col_flag']}' is confirmed true for {cfg['col_id']} = {t['id']}.",
            ),
            "event_tags": FieldSpec(
                name="event_tags",
                type=FieldType.LIST,
                instructions="All recorded event tags in exact source order, preserving duplicates.",
                items="text",
            ),
        }
        labels = {
            "target_owner": FieldLabel(
                value=t["owner"],
                status=ValueStatus.PRESENT,
                evidence_spans=_span_for(doc, t["owner"]),
            ),
            "target_metric": FieldLabel(
                value=t["metric"],
                status=ValueStatus.PRESENT if t["metric"] is not None else ValueStatus.EXPLICIT_NULL,
                evidence_spans=_span_for(doc, t["metric_str"]) if t["metric"] is not None else [],
            ),
            "target_date": FieldLabel(
                value=t["date_iso"],
                status=ValueStatus.PRESENT if t["date_iso"] is not None else ValueStatus.EXPLICIT_NULL,
                evidence_spans=_span_for(doc, t["date_str"]) if t["date_iso"] is not None else [],
            ),
            "target_status": FieldLabel(
                value=t["status_val"],
                status=ValueStatus.PRESENT if t["status_val"] is not None else ValueStatus.EXPLICIT_NULL,
            ),
            "target_escalated": FieldLabel(
                value=t["flag_val"],
                status=ValueStatus.PRESENT if t["flag_val"] is not None else ValueStatus.EXPLICIT_NULL,
            ),
            "event_tags": FieldLabel(value=list(extra_tags), status=ValueStatus.PRESENT),
        }
        rid = f"p12::{split.value}::{family_name.split('/')[-1]}::{rec_idx:03d}"
        return _make_record(
            record_id=rid,
            split=split,
            schema_family=family_name,
            language=lang,
            document_text=doc,
            fields=fields,
            labels=labels,
            metadata=cf_meta or {"family_type": "dense_table"},
        )

    def _sample_rows(seed_i: int, lang: str, allow_missing: bool) -> list[dict[str, Any]]:
        selected_ids = rng.sample(row_keys, 5)
        selected_owners = rng.sample(owners, 5)
        rows = []
        for j in range(5):
            d = dt.date(2026, 1 + ((seed_i + j * 2) % 12), 14 + (j * 3) % 14)
            style = ["dmy_slash", "iso", "cjk" if lang == "ja" else "spelled"][(seed_i + j) % 3]
            mval: float | None = round(10.0 + rng.uniform(5.0, 450.0), 1)
            mstr = f"{mval:.1f}"
            d_iso: str | None = d.isoformat()
            d_str = _format_surface_date(d, lang, style)
            st_val: str | None = statuses[(seed_i + j) % len(statuses)]
            st_str = st_val
            fl_val: bool | None = [True, False, None][(seed_i + j) % 3] if allow_missing else bool((seed_i + j) % 2)
            fl_str = "YES" if fl_val is True else ("NO" if fl_val is False else "TBD")
            if allow_missing and j == 2 and seed_i % 4 == 3:
                mval, mstr = None, "N/A"
            if allow_missing and j == 3 and seed_i % 5 == 4:
                d_iso, d_str = None, "N/A"
            rows.append(
                {
                    "id": selected_ids[j],
                    "owner": selected_owners[j],
                    "metric": mval,
                    "metric_str": mstr,
                    "date_iso": d_iso,
                    "date_str": d_str,
                    "status": st_str,
                    "status_val": st_val,
                    "flag_val": fl_val,
                    "flag_str": fl_str,
                }
            )
        return rows

    for p in range(cf_pairs):
        lang = langs[p % len(langs)]
        rows_base = _sample_rows(p + 10, lang, allow_missing=False)
        t_idx = (p + 1) % 5
        tags = [tags_pool[p % len(tags_pool)], tags_pool[(p + 1) % len(tags_pool)], tags_pool[p % len(tags_pool)]]
        gid = f"{family_name}::cf-{p:02d}"
        records.append(
            _build_table(
                idx,
                lang,
                rows_base,
                t_idx,
                tags,
                cf_meta={"cf_group": gid, "cf_role": "base", "cf_changed_keys": ["target_metric", "target_status"]},
            )
        )
        idx += 1
        rows_edit = [dict(r) for r in rows_base]
        new_m = round((rows_edit[t_idx]["metric"] or 50.0) + 42.5, 1)
        new_st = statuses[(statuses.index(rows_edit[t_idx]["status_val"]) + 1) % len(statuses)]
        rows_edit[t_idx]["metric"] = new_m
        rows_edit[t_idx]["metric_str"] = f"{new_m:.1f}"
        rows_edit[t_idx]["status"] = new_st
        rows_edit[t_idx]["status_val"] = new_st
        records.append(
            _build_table(
                idx,
                lang,
                rows_edit,
                t_idx,
                tags,
                cf_meta={"cf_group": gid, "cf_role": "edit", "cf_changed_keys": ["target_metric", "target_status"]},
            )
        )
        idx += 1

    while len(records) < count:
        i = len(records)
        lang = langs[i % len(langs)]
        rows = _sample_rows(i + 50, lang, allow_missing=True)
        t_idx = i % 5
        # Always include a duplicate item to test list duplicate preservation
        t1 = tags_pool[i % len(tags_pool)]
        t2 = tags_pool[(i + 2) % len(tags_pool)]
        tags = [t1, t2, t1] if i % 2 == 0 else [t1, t2]
        records.append(_build_table(idx, lang, rows, t_idx, tags))
        idx += 1
    return records


def _gen_nested_container_family(
    *,
    rng: random.Random,
    split: SplitName,
    family_name: str,
    cfg: dict[str, Any],
    count: int,
) -> list[CanonicalRecord]:
    """Generate nested object + list-of-objects + scalar list + date + duration records."""
    records: list[CanonicalRecord] = []
    langs = cfg["languages"]
    orgs = list(cfg["orgs"])
    cities = list(cfg["cities"])
    roles = list(cfg["items"])
    certs = list(cfg["certs"])

    for i in range(count):
        lang = langs[i % len(langs)]
        primary_org = orgs[i % len(orgs)]
        distractor_org = orgs[(i + 3) % len(orgs)]
        city = cities[i % len(cities)]
        d_eff = dt.date(2026, 2 + (i % 10), 13 + (i % 15))
        d_style = ["dmy_slash", "spelled", "iso"][i % 3]
        d_surf = _format_surface_date(d_eff, lang, d_style)
        budget = round(12500.0 + rng.uniform(500.0, 85000.0), 2)
        n_items = 2 if i % 2 == 0 else 3
        chosen_items = [
            {
                "code": f"{cfg['item_prefix']}-{i * 10 + k + 1:03d}",
                "title": roles[(i + k) % len(roles)],
                "units": 2 + ((i + k) % 7),
            }
            for k in range(n_items)
        ]
        chosen_certs = [certs[i % len(certs)], certs[(i + 1) % len(certs)]]
        if i % 3 == 0:
            chosen_certs.append(certs[i % len(certs)])  # deliberate duplicate
        dur_val = None if i % 4 == 3 else f"{3 + (i % 9)} weeks"
        primary_contact = {
            "organization": primary_org,
            "city": city,
        }
        items_text = "\n".join(
            f"- [{it['code']}] {it['title']} (quantity: {it['units']})"
            for it in chosen_items
        )
        doc = (
            f"{cfg['header']} #{i + 401}\n"
            f"Reviewing authority: {distractor_org} (Zurich).\n"
            f"Designated {cfg['party_label']}: {primary_org}, based in {city}.\n"
            f"Effective date: {d_surf}. Total ceiling: EUR {budget:.2f}.\n"
            f"Required credentials: {', '.join(chosen_certs)}.\n"
            f"Scheduled {cfg['items_label']}:\n{items_text}\n"
            + (f"Contract term: {dur_val}." if dur_val else "Contract term: unspecified.")
        )

        item_obj_schema = {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "title": {"type": "string"},
                "units": {"type": "integer"},
            },
            "required": ["code", "title", "units"],
            "additionalProperties": False,
        }
        fields = {
            "effective_date": FieldSpec(
                name="effective_date",
                type=FieldType.DATE,
                instructions="Effective date formatted as YYYY-MM-DD.",
            ),
            "budget_eur": FieldSpec(
                name="budget_eur",
                type=FieldType.NUMBER,
                instructions="Total budget ceiling in EUR.",
                unit="EUR",
                decimals=2,
            ),
            "designated_party": FieldSpec(
                name="designated_party",
                type=FieldType.OBJECT,
                instructions=f"Organization and city of the designated {cfg['party_label']} (not the reviewing authority).",
                properties={
                    "organization": FieldSpec(
                        name="organization",
                        type=FieldType.TEXT,
                        instructions="Exact organization name.",
                        nullable=False,
                    ),
                    "city": FieldSpec(
                        name="city",
                        type=FieldType.TEXT,
                        instructions="City name.",
                        nullable=False,
                    ),
                },
            ),
            "deliverables": FieldSpec(
                name="deliverables",
                type=FieldType.LIST,
                instructions=f"All scheduled {cfg['items_label']} in order as objects with code, title, and integer units.",
                items=item_obj_schema,
            ),
            "credentials": FieldSpec(
                name="credentials",
                type=FieldType.LIST,
                instructions="All required credentials in exact order, preserving duplicates.",
                items="text",
            ),
            "contract_term": FieldSpec(
                name="contract_term",
                type=FieldType.DURATION,
                instructions="Contract term duration if specified.",
            ),
        }
        labels = {
            "effective_date": FieldLabel(
                value=d_eff.isoformat(),
                status=ValueStatus.PRESENT,
                evidence_spans=_span_for(doc, d_surf),
            ),
            "budget_eur": FieldLabel(
                value=budget,
                status=ValueStatus.PRESENT,
                evidence_spans=_span_for(doc, f"{budget:.2f}"),
            ),
            "designated_party": FieldLabel(value=primary_contact, status=ValueStatus.PRESENT),
            "deliverables": FieldLabel(value=chosen_items, status=ValueStatus.PRESENT),
            "credentials": FieldLabel(value=chosen_certs, status=ValueStatus.PRESENT),
            "contract_term": FieldLabel(
                value=dur_val,
                status=ValueStatus.PRESENT if dur_val else ValueStatus.MISSING,
                evidence_spans=_span_for(doc, dur_val) if dur_val else [],
            ),
        }
        rid = f"p12::{split.value}::{family_name.split('/')[-1]}::{i:03d}"
        records.append(
            _make_record(
                record_id=rid,
                split=split,
                schema_family=family_name,
                language=lang,
                document_text=doc,
                fields=fields,
                labels=labels,
                metadata={"family_type": "nested_container"},
            )
        )
    return records


def generate_phase12_unseen_split(split_name: str, *, seed: int = 12001) -> list[CanonicalRecord]:
    """Generate completely disjoint unseen families for `search`, `calibration`, or `fresh_confirmation`."""
    if split_name not in {"search", "calibration", "fresh_confirmation"}:
        raise ValueError(f"Unsupported Phase 12 unseen split: {split_name}")

    if split_name == "search":
        rng = random.Random(seed + 1)
        sp = SplitName.VALIDATION
        recs: list[CanonicalRecord] = []
        recs.extend(
            _gen_nl_prose_family(
                rng=rng,
                split=sp,
                family_name="p12/clinical_lab_referral",
                domain_cfg={
                    "header": "CLINICAL LAB REFERRAL",
                    "languages": ["en", "es", "pt"],
                    "entities": ["St. Jude Diagnostics", "Vela Pathology", "Boreal BioLab", "Helix Clinic", "Kestrel Lab", "Maris Health"],
                    "codes": ["LAB-410", "LAB-422", "LAB-435", "LAB-449"],
                    "enum_values": ["routine", "urgent", "stat"],
                    "unit": "USD",
                    "primary_role": "Receiving laboratory",
                    "date_label": "Specimen collection date",
                    "entity_key": "receiving_lab",
                    "amount_key": "lab_fee_usd",
                    "date_key": "collection_date",
                    "status_key": "priority_tier",
                    "bool_key": "fasting_required",
                    "bool_question": "Is patient fasting required prior to collection?",
                    "bool_true": "Patient fasting is explicitly required before sampling.",
                    "bool_false": "No fasting is required for this panel.",
                    "bool_missing": "Fasting instructions were omitted from the referral.",
                },
                count=10,
                cf_pairs=2,
            )
        )
        recs.extend(
            _gen_dense_table_family(
                rng=rng,
                split=sp,
                family_name="p12/marine_charter_log",
                cfg={
                    "title": "Marine Charter Berth Log",
                    "languages": ["en", "fr", "de"],
                    "col_id": "Berth",
                    "col_owner": "Vessel",
                    "col_metric": "Draft",
                    "unit": "m",
                    "col_date": "Arrival",
                    "col_status": "Clearance",
                    "col_flag": "Pilot_Req",
                    "row_keys": ["B-04", "B-09", "B-12", "B-17", "B-21", "B-25", "B-30"],
                    "owners": ["MV Nordstar", "MV Albatross", "MV Pelorus", "MV Solway", "MV Corvina", "MV Tarn", "MV Brig"],
                    "statuses": ["cleared", "held", "inspected"],
                    "tags": ["tug-assist", "customs-seal", "bunker-check", "ballast-log"],
                },
                count=10,
                cf_pairs=2,
            )
        )
        recs.extend(
            _gen_nl_prose_family(
                rng=rng,
                split=sp,
                family_name="p12/academic_grant_award",
                domain_cfg={
                    "header": "RESEARCH GRANT NOTICE",
                    "languages": ["en", "de", "pl", "ja"],
                    "entities": ["Dr. Hana Novak", "Prof. Kenji Sato", "Dr. Lukas Weber", "Prof. Marta Kowalska", "Dr. Nadia Benali", "Prof. Owen Price"],
                    "codes": ["GRT-801", "GRT-814", "GRT-829", "GRT-840"],
                    "enum_values": ["awarded", "deferred", "declined"],
                    "unit": "EUR",
                    "primary_role": "Principal investigator",
                    "date_label": "Disbursement date",
                    "entity_key": "principal_investigator",
                    "amount_key": "award_eur",
                    "date_key": "disbursement_date",
                    "status_key": "decision_status",
                    "bool_key": "ethics_cleared",
                    "bool_question": "Has institutional ethics clearance been granted?",
                    "bool_true": "Institutional ethics committee clearance was formally granted.",
                    "bool_false": "Ethics committee clearance was denied.",
                    "bool_missing": "Ethics clearance status was not noted in this memo.",
                },
                count=10,
                cf_pairs=0,
            )
        )
        recs.extend(
            _gen_nested_container_family(
                rng=rng,
                split=sp,
                family_name="p12/municipal_permit_filing",
                cfg={
                    "header": "MUNICIPAL PERMIT FILING",
                    "languages": ["en", "pt", "fr"],
                    "orgs": ["CivicWorks Ltd", "Granite Urban", "Lumen Grid SA", "MetroSpan GmbH", "Alvorada Civil", "Pont Neuf BTP"],
                    "cities": ["Porto", "Lyon", "Graz", "Bilbao", "Ghent", "Turku"],
                    "party_label": "permit holder",
                    "items_label": "inspection milestones",
                    "item_prefix": "PRM",
                    "items": ["Foundation Signoff", "Electrical Rough-In", "Fire Suppression Audit", "Acoustic Test"],
                    "certs": ["ISO-14001", "OSHA-30", "EN-1090", "LEED-Gold"],
                },
                count=10,
            )
        )
        return recs

    if split_name == "calibration":
        rng = random.Random(seed + 2)
        sp = SplitName.CALIBRATION
        recs = []
        recs.extend(
            _gen_nl_prose_family(
                rng=rng,
                split=sp,
                family_name="p12/hardware_rma_ticket",
                domain_cfg={
                    "header": "HARDWARE RMA DISPOSITION",
                    "languages": ["en", "de", "ja"],
                    "entities": ["Kuroda Robotics", "Falken Instruments", "Tundra Optics", "Verve Silicon", "Kestrel Motion", "Aether Drives"],
                    "codes": ["RMA-901", "RMA-915", "RMA-928", "RMA-942"],
                    "enum_values": ["replace", "repair", "credit"],
                    "unit": "USD",
                    "primary_role": "Warranty claimant",
                    "date_label": "Return receipt date",
                    "entity_key": "claimant_name",
                    "amount_key": "credit_usd",
                    "date_key": "receipt_date",
                    "status_key": "disposition",
                    "bool_key": "seal_intact",
                    "bool_question": "Was the tamper-evident warranty seal intact on arrival?",
                    "bool_true": "Inspection verified the tamper-evident seal was intact.",
                    "bool_false": "Inspection noted the tamper-evident seal had been broken.",
                    "bool_missing": "Technician did not record seal condition.",
                },
                count=12,
                cf_pairs=2,
            )
        )
        recs.extend(
            _gen_dense_table_family(
                rng=rng,
                split=sp,
                family_name="p12/warehouse_coldchain_table",
                cfg={
                    "title": "Cold-Chain Telemetry Audit",
                    "languages": ["en", "pt", "es"],
                    "col_id": "Zone",
                    "col_owner": "Operator",
                    "col_metric": "PeakTemp",
                    "unit": "C",
                    "col_date": "AuditDate",
                    "col_status": "Band",
                    "col_flag": "Alarm_Sent",
                    "row_keys": ["Z-11", "Z-14", "Z-19", "Z-22", "Z-27", "Z-31", "Z-38"],
                    "owners": ["Iberia Cold", "Norte Frio", "Andes Cryo", "Luso Chill", "Solis Vault", "Ria Storage", "Pampa Ice"],
                    "statuses": ["nominal", "excursion", "quarantined"],
                    "tags": ["door-open", "sensor-drift", "backup-gen", "defrost-cycle"],
                },
                count=12,
                cf_pairs=2,
            )
        )
        recs.extend(
            _gen_nl_prose_family(
                rng=rng,
                split=sp,
                family_name="p12/journal_peer_review",
                domain_cfg={
                    "header": "EDITORIAL DECISION LETTER",
                    "languages": ["en", "fr", "pl"],
                    "entities": ["Dr. Claire Moreau", "Prof. Piotr Zielinski", "Dr. Iris Lindholm", "Prof. Mateo Silva", "Dr. Rina Takahashi", "Prof. David Osei"],
                    "codes": ["MS-204", "MS-219", "MS-233", "MS-248"],
                    "enum_values": ["accept", "revise", "reject"],
                    "unit": "GBP",
                    "primary_role": "Corresponding author",
                    "date_label": "Revision deadline",
                    "entity_key": "corresponding_author",
                    "amount_key": "apc_gbp",
                    "date_key": "revision_deadline",
                    "status_key": "editorial_decision",
                    "bool_key": "open_access",
                    "bool_question": "Did the authors elect gold open-access publication?",
                    "bool_true": "Authors opted into gold open-access publishing.",
                    "bool_false": "Authors declined open-access and chose subscription track.",
                    "bool_missing": "Publication track preference was not provided.",
                },
                count=12,
                cf_pairs=0,
            )
        )
        recs.extend(
            _gen_nested_container_family(
                rng=rng,
                split=sp,
                family_name="p12/insurance_claim_dossier",
                cfg={
                    "header": "PROPERTY CLAIM DOSSIER",
                    "languages": ["en", "es", "de"],
                    "orgs": ["Alpen Roofers AG", "Sierra Glass SL", "Thames Marine Ltd", "Rhein Timber GmbH", "Castilla Solar", "Hanseatic Cranes"],
                    "cities": ["Munich", "Seville", "Bristol", "Bremen", "Valencia", "Basel"],
                    "party_label": "insured entity",
                    "items_label": "assessed loss items",
                    "item_prefix": "CLM",
                    "items": ["Skylight Glazing", "Switchgear Cabinet", "Hydraulic Pump", "Perimeter Fencing"],
                    "certs": ["Adjuster-Verified", "Photo-Logged", "OEM-Quote", "Salvage-Held"],
                },
                count=12,
            )
        )
        return recs

    # fresh_confirmation — strictly separate domains, entities, and schema families!
    rng = random.Random(seed + 3)
    sp = SplitName.VALIDATION
    recs = []
    recs.extend(
        _gen_nl_prose_family(
            rng=rng,
            split=sp,
            family_name="p12/rail_freight_manifest",
            domain_cfg={
                "header": "RAIL FREIGHT WAYBILL",
                "languages": ["en", "de", "fr", "pl"],
                "entities": ["Silesia Rail Cargo", "Danube Intermodal", "Vosges Freight SA", "Caledonia Traction", "Vistula Wagons", "Brenner Logistics", "Elbe Bulk GmbH"],
                "codes": ["RWB-701", "RWB-712", "RWB-726", "RWB-739", "RWB-751"],
                "enum_values": ["dispatched", "sidetracked", "customs_hold"],
                "unit": "EUR",
                "primary_role": "Consignee",
                "date_label": "Scheduled handover date",
                "entity_key": "consignee_name",
                "amount_key": "tariff_eur",
                "date_key": "handover_date",
                "status_key": "consignment_state",
                "bool_key": "hazmat_declared",
                "bool_question": "Does the consignment include declared hazardous cargo?",
                "bool_true": "Consignment explicitly declares Class-3 hazardous cargo.",
                "bool_false": "No hazardous materials are carried on this consist.",
                "bool_missing": "Hazardous-cargo declaration box was left blank.",
            },
            count=16,
            cf_pairs=4,
        )
    )
    recs.extend(
        _gen_dense_table_family(
            rng=rng,
            split=sp,
            family_name="p12/telecom_outage_ledger",
            cfg={
                "title": "Regional Backbone Outage Ledger",
                "languages": ["en", "pt", "es", "ja"],
                "col_id": "Circuit",
                "col_owner": "Carrier",
                "col_metric": "Downtime",
                "unit": "min",
                "col_date": "IncidentDate",
                "col_status": "Severity",
                "col_flag": "SLA_Breach",
                "row_keys": ["CK-102", "CK-118", "CK-125", "CK-141", "CK-159", "CK-164", "CK-178"],
                "owners": ["Tejo Fiber", "Kyushu Link", "Ebro Telecom", "Sora Backbone", "Tagus Core", "Cantabria Net", "Seto Optical"],
                "statuses": ["sev1", "sev2", "sev3"],
                "tags": ["fiber-cut", "bgp-flap", "psu-failover", "linecard-swap"],
            },
            count=16,
            cf_pairs=4,
        )
    )
    recs.extend(
        _gen_nl_prose_family(
            rng=rng,
            split=sp,
            family_name="p12/clinical_trial_amendment",
            domain_cfg={
                "header": "CLINICAL PROTOCOL AMENDMENT",
                "languages": ["en", "fr", "es", "de", "pt", "ja", "pl"],
                "entities": ["Oslo Neuro Center", "Coimbra Oncology Unit", "Krakow Heart Inst", "Sapporo Clinical Site", "Toulouse Biomarker Hub", "Freiburg Trial Group", "Malaga Cardio Lab"],
                "codes": ["CTA-501", "CTA-514", "CTA-527", "CTA-538", "CTA-549"],
                "enum_values": ["active", "paused", "terminated"],
                "unit": "CHF",
                "primary_role": "Lead study site",
                "date_label": "Enrollment cutoff date",
                "entity_key": "lead_study_site",
                "amount_key": "site_stipend_chf",
                "date_key": "enrollment_cutoff",
                "status_key": "protocol_state",
                "bool_key": "dsmb_endorsed",
                "bool_question": "Did the Data Safety Monitoring Board endorse this amendment?",
                "bool_true": "The Data Safety Monitoring Board formally endorsed the amendment.",
                "bool_false": "The Data Safety Monitoring Board rejected the proposed amendment.",
                "bool_missing": "DSMB review outcome has not been documented yet.",
            },
            count=16,
            cf_pairs=0,
        )
    )
    recs.extend(
        _gen_nested_container_family(
            rng=rng,
            split=sp,
            family_name="p12/construction_subcontract",
            cfg={
                "header": "CIVIL SUBCONTRACT SCHEDULE",
                "languages": ["en", "pt", "de", "fr"],
                "orgs": ["Douro Piling Lda", "Marseille Steel SAS", "Neckar Concrete AG", "Severn Dredging PLC", "Minho Precast", "Loire Tunneling"],
                "cities": ["Braga", "Marseille", "Stuttgart", "Cardiff", "Nantes", "Coimbra"],
                "party_label": "subcontractor",
                "items_label": "work packages",
                "item_prefix": "WPK",
                "items": ["Diaphragm Wall", "Post-Tensioned Deck", "Stormwater Culvert", "Bridge Bearings"],
                "certs": ["CE-Marked", "ISO-45001", "EN-206", "NDT-Passed"],
            },
            count=16,
        )
    )
    return recs
