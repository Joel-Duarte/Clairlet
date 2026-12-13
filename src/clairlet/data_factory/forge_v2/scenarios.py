"""Compositional semantic scenario programs for Clairlet Forge v2.

Implements 14 distinct, world-state-driven semantic scenario programs that compose
orthogonally with all 18 document renderers across 5 verified languages.
Each program separates `build_world(...)` from `compile_bundle(world, rng)` so
counterfactual perturbations can mutate the structured world state directly and
recompile with deterministic phrasing alignment.
"""

from __future__ import annotations

import calendar
import datetime as dt
import random
from typing import Any

from clairlet.data_factory.forge_v2.multilingual import (
    DEFAULT_CURRENCY_BY_LANG,
    FICTIONAL_HUBS,
    LANG_PACKS,
    PRODUCT_CATALOG,
    ROLE_LABELS,
    format_currency_locale,
    format_date_locale,
    format_duration_locale,
    format_number_locale,
    format_time_locale,
    localize_product_name,
    random_fictional_name,
    random_fictional_org,
)
from clairlet.data_factory.forge_v2.world_state import (
    BookingRecord,
    DecisionClause,
    FactAtom,
    NumericMeasurement,
    OrgEntity,
    PersonEntity,
    ProductItem,
    RevisionRecord,
    ScenarioBundle,
    SlotTargetSpec,
    TimelineEvent,
    WorldState,
)

# Reusable closed-vocabulary enum sets (keeps XGrammar grammar cache compact & fast!)
ENUM_SETS: dict[str, list[str]] = {
    "priority": ["low", "standard", "high", "critical"],
    "approval_status": ["approved", "denied", "conditional", "revoked"],
    "shipment_mode": ["air", "sea", "rail", "road"],
    "compliance_verdict": ["compliant", "non_compliant", "exempt", "remediation_required"],
    "booking_status": ["confirmed", "cancelled", "rescheduled", "standby"],
    "triage_level": ["routine", "urgent", "emergent", "observation"],
    "payment_terms": ["net_15", "net_30", "net_60", "prepaid"],
    "shift_window": ["morning", "afternoon", "night", "weekend"],
}

# Verified localized surface phrases for enum values so documents read authentically in all 5 languages
ENUM_LOCALIZED_SURFACE: dict[str, dict[str, str]] = {
    "low": {"en": "low", "pt": "baixa (low)", "es": "baja (low)", "fr": "faible (low)", "de": "niedrig (low)"},
    "standard": {"en": "standard", "pt": "padrão (standard)", "es": "estándar (standard)", "fr": "standard", "de": "Standard (standard)"},
    "high": {"en": "high", "pt": "alta (high)", "es": "alta (high)", "fr": "élevée (high)", "de": "hoch (high)"},
    "critical": {"en": "critical", "pt": "crítica (critical)", "es": "crítica (critical)", "fr": "critique (critical)", "de": "kritisch (critical)"},
    "approved": {"en": "approved", "pt": "aprovado (approved)", "es": "aprobado (approved)", "fr": "approuvé (approved)", "de": "genehmigt (approved)"},
    "denied": {"en": "denied", "pt": "negado (denied)", "es": "denegado (denied)", "fr": "refusé (denied)", "de": "abgelehnt (denied)"},
    "conditional": {"en": "conditional", "pt": "condicional (conditional)", "es": "condicional (conditional)", "fr": "conditionnel (conditional)", "de": "bedingt (conditional)"},
    "revoked": {"en": "revoked", "pt": "revogado (revoked)", "es": "revocado (revoked)", "fr": "révoqué (revoked)", "de": "widerrufen (revoked)"},
    "air": {"en": "air freight (air)", "pt": "transporte aéreo (air)", "es": "transporte aéreo (air)", "fr": "fret aérien (air)", "de": "Luftfracht (air)"},
    "sea": {"en": "sea freight (sea)", "pt": "transporte marítimo (sea)", "es": "transporte marítimo (sea)", "fr": "fret maritime (sea)", "de": "Seefracht (sea)"},
    "rail": {"en": "rail freight (rail)", "pt": "transporte ferroviário (rail)", "es": "transporte ferroviario (rail)", "fr": "fret ferroviaire (rail)", "de": "Schienenfracht (rail)"},
    "road": {"en": "road freight (road)", "pt": "transporte rodoviário (road)", "es": "transporte terrestre (road)", "fr": "fret routier (road)", "de": "Straßenfracht (road)"},
    "compliant": {"en": "compliant", "pt": "conforme (compliant)", "es": "conforme (compliant)", "fr": "conforme (compliant)", "de": "konform (compliant)"},
    "non_compliant": {"en": "non-compliant (non_compliant)", "pt": "não conforme (non_compliant)", "es": "no conforme (non_compliant)", "fr": "non conforme (non_compliant)", "de": "nicht konform (non_compliant)"},
    "exempt": {"en": "exempt", "pt": "isento (exempt)", "es": "exento (exempt)", "fr": "exempté (exempt)", "de": "befreit (exempt)"},
    "remediation_required": {"en": "remediation required (remediation_required)", "pt": "correção exigida (remediation_required)", "es": "remediación requerida (remediation_required)", "fr": "remédiation requise (remediation_required)", "de": "Nachbesserung erforderlich (remediation_required)"},
    "confirmed": {"en": "confirmed", "pt": "confirmada (confirmed)", "es": "confirmada (confirmed)", "fr": "confirmée (confirmed)", "de": "bestätigt (confirmed)"},
    "cancelled": {"en": "cancelled", "pt": "cancelada (cancelled)", "es": "cancelada (cancelled)", "fr": "annulée (cancelled)", "de": "storniert (cancelled)"},
    "rescheduled": {"en": "rescheduled", "pt": "remarcada (rescheduled)", "es": "reprogramada (rescheduled)", "fr": "reportée (rescheduled)", "de": "verschoben (rescheduled)"},
    "standby": {"en": "standby", "pt": "lista de espera (standby)", "es": "en espera (standby)", "fr": "en attente (standby)", "de": "Warteliste (standby)"},
    "routine": {"en": "routine", "pt": "rotina (routine)", "es": "rutina (routine)", "fr": "routine", "de": "Routine (routine)"},
    "urgent": {"en": "urgent", "pt": "urgente (urgent)", "es": "urgente (urgent)", "fr": "urgent", "de": "dringend (urgent)"},
    "emergent": {"en": "emergent", "pt": "emergencial (emergent)", "es": "emergente (emergent)", "fr": "urgence immédiate (emergent)", "de": "Notfall (emergent)"},
    "observation": {"en": "observation", "pt": "observação (observation)", "es": "observación (observation)", "fr": "observation", "de": "Beobachtung (observation)"},
    "net_15": {"en": "Net 15 days (net_15)", "pt": "15 dias líquidos (net_15)", "es": "Neto 15 días (net_15)", "fr": "Net 15 jours (net_15)", "de": "Netto 15 Tage (net_15)"},
    "net_30": {"en": "Net 30 days (net_30)", "pt": "30 dias líquidos (net_30)", "es": "Neto 30 días (net_30)", "fr": "Net 30 jours (net_30)", "de": "Netto 30 Tage (net_30)"},
    "net_60": {"en": "Net 60 days (net_60)", "pt": "60 dias líquidos (net_60)", "es": "Neto 60 días (net_60)", "fr": "Net 60 jours (net_60)", "de": "Netto 60 Tage (net_60)"},
    "prepaid": {"en": "Prepaid (prepaid)", "pt": "Pré-pago (prepaid)", "es": "Prepago (prepaid)", "fr": "Prépayé (prepaid)", "de": "Vorkasse (prepaid)"},
    "morning": {"en": "morning shift (morning)", "pt": "turno manhã (morning)", "es": "turno mañana (morning)", "fr": "équipe matin (morning)", "de": "Frühschicht (morning)"},
    "afternoon": {"en": "afternoon shift (afternoon)", "pt": "turno tarde (afternoon)", "es": "turno tarde (afternoon)", "fr": "équipe après-midi (afternoon)", "de": "Spätschicht (afternoon)"},
    "night": {"en": "night shift (night)", "pt": "turno noturno (night)", "es": "turno nocturno (night)", "fr": "équipe nuit (night)", "de": "Nachtschicht (night)"},
    "weekend": {"en": "weekend shift (weekend)", "pt": "turno fim de semana (weekend)", "es": "turno fin de semana (weekend)", "fr": "équipe week-end (weekend)", "de": "Wochenendschicht (weekend)"},
}


def _loc(lang: str, en: str, pt: str, es: str, fr: str, de: str) -> str:
    return {"en": en, "pt": pt, "es": es, "fr": fr, "de": de}[lang]


def _pick_instr(rng: random.Random, options: tuple[str, ...]) -> str:
    return rng.choice(options)


def _make_fact(
    *,
    fact_id: str,
    section: str,
    key_label: str,
    value_surface: str,
    prose_variants: list[str],
    evidence_anchor: str,
    role: str = "primary",
    entity_ref: str | None = None,
) -> FactAtom:
    """Construct a `FactAtom` while asserting that `evidence_anchor` survives verbatim."""
    if evidence_anchor not in value_surface:
        raise ValueError(f"evidence_anchor {evidence_anchor!r} missing from value_surface {value_surface!r}")
    for idx, sent in enumerate(prose_variants):
        if evidence_anchor not in sent:
            raise ValueError(f"evidence_anchor {evidence_anchor!r} missing from prose variant {idx}: {sent!r}")
    return FactAtom(
        fact_id=fact_id,
        section=section,
        key_label=key_label,
        value_surface=value_surface,
        prose_variants=prose_variants,
        evidence_anchor=evidence_anchor,
        role=role,
        entity_ref=entity_ref,
    )


def _base_world(
    rng: random.Random,
    lang: str,
    scenario_family: str,
    seed: int,
) -> WorldState:
    """Create a fresh fictional world with unique synthetic orgs, people, reference date, and doc code."""
    year = rng.choice([2024, 2025, 2026, 2028])
    month = rng.randint(1, 12)
    max_day = calendar.monthrange(year, month)[1]
    ref_date = dt.date(year, month, rng.randint(1, min(28, max_day)))

    currency = rng.choice(DEFAULT_CURRENCY_BY_LANG[lang])
    hubs = list(FICTIONAL_HUBS[lang])
    rng.shuffle(hubs)

    used_orgs: set[str] = set()
    org1_name = random_fictional_org(rng, lang, used_orgs)
    used_orgs.add(org1_name)
    org2_name = random_fictional_org(rng, lang, used_orgs)
    used_orgs.add(org2_name)
    org3_name = random_fictional_org(rng, lang, used_orgs)
    used_orgs.add(org3_name)

    primary_org = OrgEntity(
        entity_id="org_primary",
        name=org1_name,
        reg_code=f"REG-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
        site=hubs[0],
        currency=currency,
        role="primary",
    )
    counterparty_org = OrgEntity(
        entity_id="org_counterparty",
        name=org2_name,
        reg_code=f"REG-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
        site=hubs[1],
        currency=currency,
        role="counterparty",
    )
    auditor_org = OrgEntity(
        entity_id="org_secondary",
        name=org3_name,
        reg_code=f"REG-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
        site=hubs[2],
        currency=currency,
        role="auditor",
    )

    roles = ("requester", "approver", "auditor", "vendor_rep", "coordinator", "witness")
    depts = ("Operations", "Finance", "Quality", "Compliance", "Logistics", "Engineering")
    used_names: set[str] = set()
    people: list[PersonEntity] = []
    for idx, role_key in enumerate(roles):
        full = random_fictional_name(rng, lang, used_names)
        used_names.add(full)
        emp_code = f"EMP-{rng.randint(1000, 9999)}"
        slug = full.lower().replace(" ", ".").replace("'", "")
        people.append(
            PersonEntity(
                entity_id=f"p_{role_key}",
                full_name=full,
                role=role_key,
                role_label=ROLE_LABELS[role_key][lang],
                department=depts[idx],
                employee_code=emp_code,
                fake_email=f"{slug}@example.invalid",
            )
        )

    doc_prefix = rng.choice(["DOC", "REF", "ORD", "CASE", "LOG", "AUD", "REQ", "FIN"])
    doc_code = f"{doc_prefix}-{year}-{rng.randint(10000, 99999)}"
    world_id = f"w_{scenario_family}_{seed}_{rng.randint(1000, 9999)}"

    return WorldState(
        world_id=world_id,
        seed=seed,
        language=lang,
        scenario_family=scenario_family,
        reference_date=ref_date,
        doc_code=doc_code,
        currency=currency,
        primary_org=primary_org,
        counterparty_org=counterparty_org,
        secondary_orgs=[auditor_org],
        people=people,
    )


def _spec_dict(
    name: str,
    field_type: str,
    instructions: str,
    *,
    nullable: bool = True,
    integer: bool | None = None,
    decimals: int | None = None,
    unit: str | None = None,
    enum: list[str] | None = None,
    items: Any = None,
    max_items: int | None = None,
    properties: dict[str, dict[str, Any]] | None = None,
    ordered: bool = True,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "name": name,
        "type": field_type,
        "instructions": instructions,
        "nullable": nullable,
        "ordered": ordered,
    }
    if integer is not None:
        d["integer"] = integer
    if decimals is not None:
        d["decimals"] = decimals
    if unit is not None:
        d["unit"] = unit
    if enum is not None:
        d["enum"] = enum
    if items is not None:
        d["items"] = items
    if max_items is not None:
        d["max_items"] = max_items
    if properties is not None:
        # Always alphabetically sorted keys to align with XGrammar compiled schema
        d["properties"] = {k: properties[k] for k in sorted(properties)}
    if constraints is not None:
        d["constraints"] = constraints
    return d


def _skills(primary: str, lang: str, *extras: str) -> list[str]:
    out = [primary]
    for s in extras:
        if s not in out:
            out.append(s)
    if lang != "en" and "multilingual_extraction" not in out:
        out.append("multilingual_extraction")
    return out


class BaseScenarioProgram:
    """Abstract base for orthogonal world-state scenario programs."""

    family_name: str = ""
    supported_types: tuple[str, ...] = ()

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        raise NotImplementedError

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Scenario 1: Competing Dates, First/Last Occurrence & Relative Intervals
# ---------------------------------------------------------------------------
class CompetingDatesTimelineScenario(BaseScenarioProgram):
    family_name = "competing_dates_timeline"
    supported_types = ("date", "duration", "text", "boolean")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        # Force interesting leap-year and month-end transitions ~40% of the time
        if rng.random() < 0.4:
            yr = rng.choice([2024, 2028, 2025])
            w.reference_date = dt.date(yr, 2, rng.choice([18, 20, 25]))
        d_first = w.reference_date - dt.timedelta(days=rng.randint(12, 28))
        d_mid = w.reference_date - dt.timedelta(days=rng.randint(3, 10))
        d_last = w.reference_date + dt.timedelta(days=rng.randint(4, 18))
        grace_days = rng.choice([7, 10, 14, 21, 30, 45])
        d_deadline = w.reference_date + dt.timedelta(days=grace_days)
        on_time = rng.random() < 0.55

        w.events = [
            TimelineEvent("ev_first", "inspection", "Initial Inspection", d_first, actor_id=w.people[2].entity_id),
            TimelineEvent("ev_mid", "inspection", "Follow-up Inspection", d_mid, actor_id=w.people[4].entity_id),
            TimelineEvent("ev_last", "inspection", "Final Inspection", d_last, actor_id=w.people[1].entity_id),
            TimelineEvent("ev_deadline", "deadline", "Compliance Deadline", d_deadline, duration_iso=f"P{grace_days}D"),
        ]
        w.extra = {
            "grace_days": grace_days,
            "on_time": on_time,
            "site_code": f"SITE-{rng.randint(100, 999)}",
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        ev_first, ev_mid, ev_last, ev_deadline = world.events[:4]
        assert ev_first.event_date and ev_mid.event_date and ev_last.event_date and ev_deadline.event_date
        grace_days = int(world.extra["grace_days"])
        on_time = bool(world.extra["on_time"])
        site_code = str(world.extra["site_code"])

        s_first = format_date_locale(ev_first.event_date, lang, rng.randint(0, 4))
        s_mid = format_date_locale(ev_mid.event_date, lang, rng.randint(0, 4))
        s_last = format_date_locale(ev_last.event_date, lang, rng.randint(0, 4))
        s_ref = format_date_locale(world.reference_date, lang, rng.randint(0, 4))
        s_grace, iso_grace = format_duration_locale(days=grace_days, lang=lang, style=rng.randint(0, 3))

        inspector_last = world.people[1]
        status_phrase = (
            _loc(lang, "completed on schedule without delay", "concluída dentro do prazo sem atraso",
                 "completada a tiempo sin retraso", "achevée dans les délais sans retard",
                 "fristgerecht ohne Verzögerung abgeschlossen")
            if on_time
            else _loc(lang, "not completed on schedule (overdue)", "não concluída no prazo (em atraso)",
                      "no completada a tiempo (atrasada)", "non achevée dans les délais (en retard)",
                      "nicht fristgerecht abgeschlossen (überfällig)")
        )

        facts = [
            _make_fact(
                fact_id="f_ref",
                section="header",
                key_label=LANG_PACKS[lang].ref_date_label,
                value_surface=s_ref,
                prose_variants=[
                    _loc(lang, f"Filing reference date was recorded as {s_ref}.",
                         f"A data de referência do registro foi definida em {s_ref}.",
                         f"La fecha de referencia del expediente quedó registrada el {s_ref}.",
                         f"La date de référence du dossier a été fixée au {s_ref}.",
                         f"Das Referenzdatum der Akte wurde auf den {s_ref} festgelegt."),
                    _loc(lang, f"All relative deadlines are anchored to {s_ref}.",
                         f"Todos os prazos relativos têm como base {s_ref}.",
                         f"Todos los plazos relativos se calculan a partir de {s_ref}.",
                         f"Tous les délais relatifs sont calculés à compter du {s_ref}.",
                         f"Alle relativen Fristen beziehen sich auf den {s_ref}."),
                ],
                evidence_anchor=s_ref,
            ),
            _make_fact(
                fact_id="f_first",
                section="timeline",
                key_label=_loc(lang, "First Inspection Date", "Primeira Inspeção", "Primera Inspección", "Première Inspection", "Erste Prüfung"),
                value_surface=s_first,
                prose_variants=[
                    _loc(lang, f"The earliest site inspection occurred on {s_first} at {site_code}.",
                         f"A primeira inspeção na unidade {site_code} ocorreu em {s_first}.",
                         f"La primera inspección en la sede {site_code} tuvo lugar el {s_first}.",
                         f"La première inspection sur le site {site_code} a eu lieu le {s_first}.",
                         f"Die früheste Standortprüfung in {site_code} fand am {s_first} statt."),
                    _loc(lang, f"Initial inspection log entry for {site_code}: {s_first}.",
                         f"Registro da inspeção inicial em {site_code}: {s_first}.",
                         f"Asiento de la inspección inicial en {site_code}: {s_first}.",
                         f"Entrée d'inspection initiale pour {site_code} : {s_first}.",
                         f"Erster Prüfprotokolleintrag für {site_code}: {s_first}."),
                ],
                evidence_anchor=s_first,
            ),
            _make_fact(
                fact_id="f_mid",
                section="timeline",
                key_label=_loc(lang, "Interim Inspection Date", "Inspeção Intermediária", "Inspección Intermedia", "Inspection Intermédiaire", "Zwischenprüfung"),
                value_surface=s_mid,
                prose_variants=[
                    _loc(lang, f"An interim follow-up check was logged on {s_mid}.",
                         f"Uma verificação intermediária foi registrada em {s_mid}.",
                         f"Se registró una revisión intermedia el {s_mid}.",
                         f"Un contrôle intermédiaire a été consigné le {s_mid}.",
                         f"Eine Zwischenkontrolle wurde am {s_mid} vermerkt."),
                ],
                evidence_anchor=s_mid,
                role="distractor",
            ),
            _make_fact(
                fact_id="f_last",
                section="timeline",
                key_label=_loc(lang, "Latest Inspection Date", "Última Inspeção", "Última Inspección", "Dernière Inspection", "Letzte Prüfung"),
                value_surface=f"{s_last} ({inspector_last.full_name})",
                prose_variants=[
                    _loc(lang, f"The most recent inspection was conducted on {s_last} by {inspector_last.full_name}.",
                         f"A inspeção mais recente foi realizada em {s_last} por {inspector_last.full_name}.",
                         f"La inspección más reciente fue realizada el {s_last} por {inspector_last.full_name}.",
                         f"L'inspection la plus récente a été menée le {s_last} par {inspector_last.full_name}.",
                         f"Die jüngste Prüfung wurde am {s_last} von {inspector_last.full_name} durchgeführt."),
                    _loc(lang, f"Final scheduled inspection date: {s_last}, led by {inspector_last.full_name}.",
                         f"Data da última inspeção programada: {s_last}, conduzida por {inspector_last.full_name}.",
                         f"Fecha de la última inspección programada: {s_last}, dirigida por {inspector_last.full_name}.",
                         f"Date de la dernière inspection prévue : {s_last}, dirigée par {inspector_last.full_name}.",
                         f"Datum der letzten geplanten Prüfung: {s_last}, geleitet von {inspector_last.full_name}."),
                ],
                evidence_anchor=s_last,
            ),
            _make_fact(
                fact_id="f_grace",
                section="clauses",
                key_label=_loc(lang, "Cure Period Window", "Prazo de Carência", "Plazo de Subsanación", "Délai de Régularisation", "Nachfrist"),
                value_surface=f"{s_grace}",
                prose_variants=[
                    _loc(lang, f"Compliance remediation deadline falls exactly {s_grace} after the reference date.",
                         f"O prazo final de regularização vence exatamente {s_grace} após a data de referência.",
                         f"El vencimiento de subsanación se cumple exactamente {s_grace} después de la fecha de referencia.",
                         f"L'échéance de mise en conformité intervient exactement {s_grace} après la date de référence.",
                         f"Die Erfüllungsfrist endet genau {s_grace} nach dem Referenzdatum."),
                    _loc(lang, f"Allowed cure duration from reference date: {s_grace}.",
                         f"Duração permitida de carência a partir da data de referência: {s_grace}.",
                         f"Duración de subsanación autorizada desde la fecha de referencia: {s_grace}.",
                         f"Durée de régularisation accordée depuis la date de référence : {s_grace}.",
                         f"Zulässige Nachfrist ab Referenzdatum: {s_grace}."),
                ],
                evidence_anchor=s_grace,
            ),
            _make_fact(
                fact_id="f_ontime",
                section="notes",
                key_label=_loc(lang, "Schedule Adherence", "Cumprimento do Prazo", "Cumplimiento del Plazo", "Respect du Calendrier", "Termintreue"),
                value_surface=f"{site_code}: {status_phrase}",
                prose_variants=[
                    _loc(lang, f"Audit review for {site_code} confirmed the milestone was {status_phrase}.",
                         f"A revisão de auditoria de {site_code} confirmou que a etapa foi {status_phrase}.",
                         f"La auditoría de {site_code} confirmó que el hito quedó {status_phrase}.",
                         f"L'audit de {site_code} a confirmé que le jalon a été {status_phrase}.",
                         f"Die Prüfung für {site_code} bestätigte, dass der Meilenstein {status_phrase} wurde."),
                ],
                evidence_anchor=status_phrase,
            ),
        ]

        i_last = _pick_instr(rng, (
            "Extract the latest (most recent) inspection date in YYYY-MM-DD format.",
            "Return the ISO date (YYYY-MM-DD) of the final inspection among all inspections listed.",
            "Identify the last inspection date chronologically as YYYY-MM-DD.",
        ))
        i_first = _pick_instr(rng, (
            "Extract the earliest (first) inspection date in YYYY-MM-DD format.",
            "Return the ISO date (YYYY-MM-DD) of the initial site inspection.",
        ))
        i_dead = _pick_instr(rng, (
            "Compute the exact compliance remediation deadline date (YYYY-MM-DD) by adding the cure period to the reference date.",
            "Return the absolute ISO deadline date (YYYY-MM-DD) computed from the reference date plus the stated cure period.",
        ))
        i_dur = _pick_instr(rng, (
            "Return the cure period duration as a strict ISO 8601 duration string.",
            "Extract the allowed remediation window as an ISO 8601 duration (e.g., P14D).",
        ))
        i_lead = _pick_instr(rng, (
            "Extract the full name of the person who led the latest inspection.",
            "Copy the exact name of the inspector assigned to the final inspection.",
        ))
        i_bool = _pick_instr(rng, (
            "Return true if the audit confirmed the milestone was completed on schedule, or false if it was not completed on schedule.",
            "Was the audited milestone completed on schedule without delay?",
        ))

        targets = [
            SlotTargetSpec(
                field_name="latest_inspection_date",
                field_type="date",
                field_spec=_spec_dict("latest_inspection_date", "date", i_last),
                field_instructions=i_last,
                semantic_skill="first_last_occurrence",
                semantic_skills=_skills("first_last_occurrence", lang, "competing_dates", "locale_formatting"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=ev_last.event_date.isoformat(),
                evidence_fact_ids=["f_last"],
                evidence_anchors=[s_last],
                required_surface_markers=[s_first, s_last],
                counterfactual_key="latest_inspection_date",
            ),
            SlotTargetSpec(
                field_name="first_inspection_date",
                field_type="date",
                field_spec=_spec_dict("first_inspection_date", "date", i_first),
                field_instructions=i_first,
                semantic_skill="earlier_later_event",
                semantic_skills=_skills("earlier_later_event", lang, "competing_dates"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=ev_first.event_date.isoformat(),
                evidence_fact_ids=["f_first"],
                evidence_anchors=[s_first],
                required_surface_markers=[s_first, s_mid],
                counterfactual_key="first_inspection_date",
            ),
            SlotTargetSpec(
                field_name="compliance_deadline_date",
                field_type="date",
                field_spec=_spec_dict("compliance_deadline_date", "date", i_dead),
                field_instructions=i_dead,
                semantic_skill="relative_date_interval",
                semantic_skills=_skills("relative_date_interval", lang, "temporal_relation"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=ev_deadline.event_date.isoformat(),
                evidence_fact_ids=["f_ref", "f_grace"],
                evidence_anchors=[s_ref, s_grace],
                required_surface_markers=[s_ref, s_grace],
                counterfactual_key="compliance_deadline_date",
            ),
            SlotTargetSpec(
                field_name="cure_period_duration",
                field_type="duration",
                field_spec=_spec_dict(
                    "cure_period_duration", "duration", i_dur,
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions=i_dur,
                semantic_skill="relative_date_interval",
                semantic_skills=_skills("relative_date_interval", lang, "locale_formatting"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=iso_grace,
                evidence_fact_ids=["f_grace"],
                evidence_anchors=[s_grace],
                counterfactual_key="cure_period_duration",
            ),
            SlotTargetSpec(
                field_name="latest_inspector_name",
                field_type="text",
                field_spec=_spec_dict("latest_inspector_name", "text", i_lead),
                field_instructions=i_lead,
                semantic_skill="multi_entity_attribution",
                semantic_skills=_skills("multi_entity_attribution", lang, "first_last_occurrence"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=inspector_last.full_name,
                evidence_fact_ids=["f_last"],
                evidence_anchors=[inspector_last.full_name],
                counterfactual_key="latest_inspector_name",
            ),
            SlotTargetSpec(
                field_name="milestone_completed_on_schedule",
                field_type="boolean",
                field_spec=_spec_dict("milestone_completed_on_schedule", "boolean", i_bool),
                field_instructions=i_bool,
                semantic_skill="boolean_negation",
                semantic_skills=_skills("boolean_negation", lang, "boolean_entailment"),
                difficulty="medium",
                observability_state="present" if on_time else "false",
                expected_status="present",
                expected_value=on_time,
                evidence_fact_ids=["f_ontime"],
                evidence_anchors=[status_phrase],
                counterfactual_key="milestone_completed_on_schedule",
            ),
        ]

        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=site_code,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 2: Original vs Revised / Superseded Records & Amendments
# ---------------------------------------------------------------------------
class AmendmentSupersessionScenario(BaseScenarioProgram):
    family_name = "amendment_supersession"
    supported_types = ("number", "date", "text", "enum", "boolean")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        orig_amt = round(rng.uniform(1200.0, 9500.0), 2)
        delta = round(rng.uniform(150.0, 1400.0), 2)
        rev_amt = round(orig_amt + (delta if rng.random() < 0.6 else -min(delta, orig_amt * 0.5)), 2)

        orig_date = w.reference_date + dt.timedelta(days=rng.randint(5, 15))
        rev_date = orig_date + dt.timedelta(days=rng.randint(8, 25))
        orig_terms = rng.choice(ENUM_SETS["payment_terms"])
        rev_terms = rng.choice([t for t in ENUM_SETS["payment_terms"] if t != orig_terms])
        penalty_waived = rng.random() < 0.5

        amend_ref = f"AMD-{rng.randint(2, 9)}"
        w.revisions = [
            RevisionRecord("r_amt", "contract_amount", orig_amt, rev_amt, amend_ref, w.reference_date),
            RevisionRecord("r_date", "delivery_date", orig_date, rev_date, amend_ref, w.reference_date),
            RevisionRecord("r_terms", "payment_terms", orig_terms, rev_terms, amend_ref, w.reference_date),
        ]
        w.extra = {
            "amendment_ref": amend_ref,
            "orig_assignee": w.people[0].full_name,
            "rev_assignee": w.people[3].full_name,
            "penalty_waived": penalty_waived,
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        lp = LANG_PACKS[lang]
        r_amt, r_date, r_terms = world.revisions[:3]
        amend_ref = str(world.extra["amendment_ref"])
        orig_assignee = str(world.extra["orig_assignee"])
        rev_assignee = str(world.extra["rev_assignee"])
        penalty_waived = bool(world.extra["penalty_waived"])

        s_orig_amt = format_currency_locale(float(r_amt.original_value), world.currency, lang, rng.randint(0, 2))
        s_rev_amt = format_currency_locale(float(r_amt.revised_value), world.currency, lang, rng.randint(0, 2))
        s_orig_date = format_date_locale(r_date.original_value, lang, rng.randint(0, 4))
        s_rev_date = format_date_locale(r_date.revised_value, lang, rng.randint(0, 4))
        s_orig_terms = ENUM_LOCALIZED_SURFACE[str(r_terms.original_value)][lang]
        s_rev_terms = ENUM_LOCALIZED_SURFACE[str(r_terms.revised_value)][lang]

        penalty_phrase = (
            _loc(lang, "late fee is waived in full (no penalty applies)", "multa por atraso dispensada integralmente (sem penalidade)",
                 "recargo por demora exento por completo (sin penalización)", "pénalité de retard entièrement dispensée (aucune pénalité)",
                 "Verspätungsgebühr vollständig erlassen (keine Vertragsstrafe)")
            if penalty_waived
            else _loc(lang, "late fee remains strictly enforceable (penalty applies)", "multa por atraso permanece exigível (penalidade aplicável)",
                      "recargo por demora sigue vigente (penalización aplicable)", "pénalité de retard demeure applicable",
                      "Verspätungsgebühr bleibt verbindlich (Vertragsstrafe gilt)")
        )

        facts = [
            _make_fact(
                fact_id="f_prec",
                section="clauses",
                key_label=_loc(lang, "Supersession Rule", "Regra de Precedência", "Regla de Precedencia", "Règle de Priorité", "Vorrangregel"),
                value_surface=lp.precedence_rule,
                prose_variants=[lp.precedence_rule],
                evidence_anchor=lp.precedence_rule,
            ),
            _make_fact(
                fact_id="f_orig_amt",
                section="financials",
                key_label=_loc(lang, "Original Contract Amount", "Valor Original", "Importe Original", "Montant Initial", "Ursprünglicher Betrag"),
                value_surface=f"{s_orig_amt} [{lp.superseded_tag}]",
                prose_variants=[
                    _loc(lang, f"The original draft budget stated {s_orig_amt} ({lp.superseded_tag} by {amend_ref}).",
                         f"O orçamento original previa {s_orig_amt} ({lp.superseded_tag} por {amend_ref}).",
                         f"El presupuesto original indicaba {s_orig_amt} ({lp.superseded_tag} por {amend_ref}).",
                         f"Le budget initial indiquait {s_orig_amt} ({lp.superseded_tag} par {amend_ref}).",
                         f"Der ursprüngliche Entwurf sah {s_orig_amt} vor ({lp.superseded_tag} durch {amend_ref})."),
                ],
                evidence_anchor=s_orig_amt,
                role="superseded",
            ),
            _make_fact(
                fact_id="f_orig_date",
                section="timeline",
                key_label=_loc(lang, "Original Delivery Date", "Entrega Original", "Entrega Original", "Livraison Initiale", "Ursprünglicher Liefertermin"),
                value_surface=f"{s_orig_date} [{lp.superseded_tag}]",
                prose_variants=[
                    _loc(lang, f"Tentative delivery was initially scheduled for {s_orig_date}, assigned to {orig_assignee} ({lp.superseded_tag}).",
                         f"A entrega inicial estava prevista para {s_orig_date}, sob {orig_assignee} ({lp.superseded_tag}).",
                         f"La entrega inicial se fijó para el {s_orig_date}, a cargo de {orig_assignee} ({lp.superseded_tag}).",
                         f"La livraison initiale était prévue le {s_orig_date}, confiée à {orig_assignee} ({lp.superseded_tag}).",
                         f"Die ursprüngliche Lieferung war für den {s_orig_date} unter {orig_assignee} geplant ({lp.superseded_tag})."),
                ],
                evidence_anchor=s_orig_date,
                role="superseded",
            ),
            _make_fact(
                fact_id="f_orig_terms",
                section="financials",
                key_label=_loc(lang, "Original Payment Terms", "Condição Original", "Condición Original", "Conditions Initiales", "Ursprüngliche Zahlungsbedingungen"),
                value_surface=f"{s_orig_terms} [{lp.superseded_tag}]",
                prose_variants=[
                    _loc(lang, f"Prior billing terms were {s_orig_terms} before revision {amend_ref}.",
                         f"As condições anteriores eram {s_orig_terms} antes da revisão {amend_ref}.",
                         f"Las condiciones previas eran {s_orig_terms} antes de la enmienda {amend_ref}.",
                         f"Les conditions antérieures étaient {s_orig_terms} avant l'avenant {amend_ref}.",
                         f"Die vorherigen Zahlungsbedingungen lauteten {s_orig_terms} vor Nachtrag {amend_ref}."),
                ],
                evidence_anchor=s_orig_terms,
                role="superseded",
            ),
            _make_fact(
                fact_id="f_rev_amt",
                section="amendments",
                key_label=f"{amend_ref} — " + _loc(lang, "Revised Amount", "Valor Revisado", "Importe Revisado", "Montant Révisé", "Revidierter Betrag"),
                value_surface=f"{amend_ref}: {s_rev_amt} [{lp.superseding_tag}]",
                prose_variants=[
                    _loc(lang, f"Under {amend_ref} ({lp.superseding_tag}), the binding contract total is revised to {s_rev_amt}.",
                         f"Pelo {amend_ref} ({lp.superseding_tag}), o valor contratual vigente foi revisado para {s_rev_amt}.",
                         f"Mediante {amend_ref} ({lp.superseding_tag}), el importe contractual vigente se revisó a {s_rev_amt}.",
                         f"En vertu de {amend_ref} ({lp.superseding_tag}), le montant contractuel en vigueur est révisé à {s_rev_amt}.",
                         f"Gemäß {amend_ref} ({lp.superseding_tag}) wird der verbindliche Vertragsbetrag auf {s_rev_amt} geändert."),
                ],
                evidence_anchor=s_rev_amt,
                role="superseding",
            ),
            _make_fact(
                fact_id="f_rev_date",
                section="amendments",
                key_label=f"{amend_ref} — " + _loc(lang, "Effective Delivery Date", "Data de Entrega Vigente", "Fecha de Entrega Vigente", "Date de Livraison Effective", "Gültiger Liefertermin"),
                value_surface=f"{s_rev_date} — {rev_assignee}",
                prose_variants=[
                    _loc(lang, f"{amend_ref} moves the binding delivery date to {s_rev_date} and reassigns delivery lead to {rev_assignee}.",
                         f"{amend_ref} altera a data de entrega vigente para {s_rev_date} e designa {rev_assignee} como responsável.",
                         f"{amend_ref} traslada la fecha de entrega vigente al {s_rev_date} y asigna como responsable a {rev_assignee}.",
                         f"{amend_ref} reporte la date de livraison effective au {s_rev_date} et désigne {rev_assignee} comme responsable.",
                         f"{amend_ref} verlegt den verbindlichen Liefertermin auf den {s_rev_date} und bestimmt {rev_assignee} als Verantwortlichen."),
                ],
                evidence_anchor=s_rev_date,
                role="superseding",
            ),
            _make_fact(
                fact_id="f_rev_terms",
                section="amendments",
                key_label=f"{amend_ref} — " + _loc(lang, "Active Payment Terms", "Condições Vigentes", "Condiciones Vigentes", "Conditions Actives", "Gültige Zahlungsbedingungen"),
                value_surface=f"{s_rev_terms}; {penalty_phrase}",
                prose_variants=[
                    _loc(lang, f"{amend_ref} establishes active payment terms of {s_rev_terms}; furthermore, the {penalty_phrase}.",
                         f"{amend_ref} fixa as condições de pagamento vigentes em {s_rev_terms}; além disso, a {penalty_phrase}.",
                         f"{amend_ref} establece condiciones vigentes de {s_rev_terms}; además, el {penalty_phrase}.",
                         f"{amend_ref} fixe les conditions actives à {s_rev_terms} ; de plus, la {penalty_phrase}.",
                         f"{amend_ref} legt die gültigen Zahlungsbedingungen auf {s_rev_terms} fest; zudem gilt: {penalty_phrase}."),
                ],
                evidence_anchor=s_rev_terms,
                role="superseding",
            ),
        ]

        i_amt = _pick_instr(rng, (
            f"Extract the active revised contract amount under {amend_ref} as a JSON number in {world.currency}.",
            f"Return the superseding binding contract total in {world.currency}, ignoring superseded draft figures.",
        ))
        i_date = _pick_instr(rng, (
            f"Extract the active delivery date after applying {amend_ref} in YYYY-MM-DD format.",
            "Return the superseding delivery date (YYYY-MM-DD), not the superseded original date.",
        ))
        i_asg = _pick_instr(rng, (
            f"Extract the full name of the revised delivery lead assigned by {amend_ref}.",
            "Who is the active reassigned delivery lead under the superseding amendment?",
        ))
        i_terms = _pick_instr(rng, (
            "Select the active payment terms enum value established by the superseding amendment.",
            "Return the binding payment terms code after applying the amendment.",
        ))
        i_pen = _pick_instr(rng, (
            "Return true if a late payment penalty still applies under the amendment, or false if the late fee is waived.",
            "Does a late payment penalty apply under the active amendment?",
        ))

        targets = [
            SlotTargetSpec(
                field_name="effective_contract_amount",
                field_type="number",
                field_spec=_spec_dict("effective_contract_amount", "number", i_amt, decimals=2, unit=world.currency),
                field_instructions=i_amt,
                semantic_skill="superseded_value",
                semantic_skills=_skills("superseded_value", lang, "original_revised_value", "locale_formatting"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=float(r_amt.revised_value),
                evidence_fact_ids=["f_rev_amt"],
                evidence_anchors=[s_rev_amt],
                required_surface_markers=[s_orig_amt, s_rev_amt, amend_ref],
                counterfactual_key="effective_contract_amount",
            ),
            SlotTargetSpec(
                field_name="effective_delivery_date",
                field_type="date",
                field_spec=_spec_dict("effective_delivery_date", "date", i_date),
                field_instructions=i_date,
                semantic_skill="original_revised_value",
                semantic_skills=_skills("original_revised_value", lang, "superseded_value", "competing_dates"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=r_date.revised_value.isoformat(),
                evidence_fact_ids=["f_rev_date"],
                evidence_anchors=[s_rev_date],
                required_surface_markers=[s_orig_date, s_rev_date],
                counterfactual_key="effective_delivery_date",
            ),
            SlotTargetSpec(
                field_name="revised_delivery_lead",
                field_type="text",
                field_spec=_spec_dict("revised_delivery_lead", "text", i_asg),
                field_instructions=i_asg,
                semantic_skill="superseded_value",
                semantic_skills=_skills("superseded_value", lang, "multi_entity_attribution"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=rev_assignee,
                evidence_fact_ids=["f_rev_date"],
                evidence_anchors=[rev_assignee],
                counterfactual_key="revised_delivery_lead",
            ),
            SlotTargetSpec(
                field_name="active_payment_terms",
                field_type="enum",
                field_spec=_spec_dict("active_payment_terms", "enum", i_terms, enum=ENUM_SETS["payment_terms"]),
                field_instructions=i_terms,
                semantic_skill="superseded_value",
                semantic_skills=_skills("superseded_value", lang, "original_revised_value"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=str(r_terms.revised_value),
                evidence_fact_ids=["f_rev_terms"],
                evidence_anchors=[s_rev_terms],
                counterfactual_key="active_payment_terms",
            ),
            SlotTargetSpec(
                field_name="late_penalty_applies",
                field_type="boolean",
                field_spec=_spec_dict("late_penalty_applies", "boolean", i_pen),
                field_instructions=i_pen,
                semantic_skill="boolean_negation",
                semantic_skills=_skills("boolean_negation", lang, "superseded_value"),
                difficulty="hard",
                observability_state="false" if penalty_waived else "present",
                expected_status="present",
                expected_value=not penalty_waived,
                evidence_fact_ids=["f_rev_terms"],
                evidence_anchors=[penalty_phrase],
                counterfactual_key="late_penalty_applies",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=amend_ref,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 3: Multi-Entity Attribution (Multiple People & Organizations)
# ---------------------------------------------------------------------------
class MultiEntityAttributionScenario(BaseScenarioProgram):
    family_name = "multi_entity_attribution"
    supported_types = ("text", "object", "enum", "date", "list")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        d_sign_buyer = w.reference_date - dt.timedelta(days=rng.randint(2, 9))
        d_sign_vendor = w.reference_date - dt.timedelta(days=rng.randint(1, 5))
        mode = rng.choice(ENUM_SETS["shipment_mode"])
        alt_mode = rng.choice([m for m in ENUM_SETS["shipment_mode"] if m != mode])
        w.events = [
            TimelineEvent("ev_buyer_sign", "signature", "Buyer Sign-off", d_sign_buyer, actor_id=w.people[1].entity_id, org_id=w.primary_org.entity_id),
            TimelineEvent("ev_vendor_sign", "signature", "Vendor Sign-off", d_sign_vendor, actor_id=w.people[3].entity_id, org_id=w.counterparty_org.entity_id),
        ]
        w.enum_states = {"counterparty_mode": mode, "secondary_mode": alt_mode}
        w.ordered_tags = [w.people[0].employee_code, w.people[1].employee_code, w.people[2].employee_code]
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        p_req, p_app, p_aud, p_ven = world.people[:4]
        org_p, org_c, org_s = world.primary_org, world.counterparty_org, world.secondary_orgs[0]
        ev_b, ev_v = world.events[:2]
        assert ev_b.event_date and ev_v.event_date
        s_db = format_date_locale(ev_b.event_date, lang, rng.randint(0, 4))
        s_dv = format_date_locale(ev_v.event_date, lang, rng.randint(0, 4))
        mode = str(world.enum_states["counterparty_mode"])
        alt_mode = str(world.enum_states["secondary_mode"])
        s_mode = ENUM_LOCALIZED_SURFACE[mode][lang]
        s_alt_mode = ENUM_LOCALIZED_SURFACE[alt_mode][lang]
        codes_str = ", ".join(world.ordered_tags)

        facts = [
            _make_fact(
                fact_id="f_org_p",
                section="parties",
                key_label=LANG_PACKS[lang].buyer_label,
                value_surface=f"{org_p.name} ({org_p.reg_code}) — {p_app.role_label}: {p_app.full_name} ({p_app.employee_code})",
                prose_variants=[
                    _loc(lang, f"{org_p.name} ({org_p.reg_code}) is represented by {p_app.role_label} {p_app.full_name} ({p_app.employee_code}), who signed on {s_db}.",
                         f"{org_p.name} ({org_p.reg_code}) é representada pelo {p_app.role_label} {p_app.full_name} ({p_app.employee_code}), que assinou em {s_db}.",
                         f"{org_p.name} ({org_p.reg_code}) está representada por {p_app.role_label} {p_app.full_name} ({p_app.employee_code}), quien firmó el {s_db}.",
                         f"{org_p.name} ({org_p.reg_code}) est représentée par {p_app.role_label} {p_app.full_name} ({p_app.employee_code}), signataire le {s_db}.",
                         f"{org_p.name} ({org_p.reg_code}) wird vertreten durch {p_app.role_label} {p_app.full_name} ({p_app.employee_code}), unterzeichnet am {s_db}."),
                ],
                evidence_anchor=org_p.name,
            ),
            _make_fact(
                fact_id="f_org_c",
                section="parties",
                key_label=LANG_PACKS[lang].vendor_label,
                value_surface=f"{org_c.name} ({org_c.reg_code}) — {p_ven.role_label}: {p_ven.full_name} ({p_ven.employee_code}); {s_dv}; {s_mode}",
                prose_variants=[
                    _loc(lang, f"Counterparty {org_c.name} ({org_c.reg_code}) appointed {p_ven.role_label} {p_ven.full_name} ({p_ven.employee_code}), executing on {s_dv} via {s_mode}.",
                         f"A contraparte {org_c.name} ({org_c.reg_code}) indicou {p_ven.role_label} {p_ven.full_name} ({p_ven.employee_code}), assinando em {s_dv} via {s_mode}.",
                         f"La contraparte {org_c.name} ({org_c.reg_code}) designó a {p_ven.role_label} {p_ven.full_name} ({p_ven.employee_code}), firmando el {s_dv} por {s_mode}.",
                         f"Le partenaire {org_c.name} ({org_c.reg_code}) a désigné {p_ven.role_label} {p_ven.full_name} ({p_ven.employee_code}), signant le {s_dv} en {s_mode}.",
                         f"Der Vertragspartner {org_c.name} ({org_c.reg_code}) benannte {p_ven.role_label} {p_ven.full_name} ({p_ven.employee_code}), Unterzeichnung am {s_dv} per {s_mode}."),
                ],
                evidence_anchor=p_ven.full_name,
            ),
            _make_fact(
                fact_id="f_org_s",
                section="parties",
                key_label=_loc(lang, "Independent Auditor Organization", "Organização Auditora", "Organización Auditora", "Organisme Auditeur", "Prüfungsgesellschaft"),
                value_surface=f"{org_s.name} ({org_s.reg_code}) — {p_aud.role_label}: {p_aud.full_name} ({p_aud.employee_code}); alt: {s_alt_mode}",
                prose_variants=[
                    _loc(lang, f"External audit by {org_s.name} ({org_s.reg_code}) is led by {p_aud.full_name} ({p_aud.employee_code}); backup transport option listed is {s_alt_mode}.",
                         f"A auditoria externa por {org_s.name} ({org_s.reg_code}) é liderada por {p_aud.full_name} ({p_aud.employee_code}); opção reserva listada: {s_alt_mode}.",
                         f"La auditoría externa de {org_s.name} ({org_s.reg_code}) está dirigida por {p_aud.full_name} ({p_aud.employee_code}); opción de respaldo: {s_alt_mode}.",
                         f"L'audit externe par {org_s.name} ({org_s.reg_code}) est mené par {p_aud.full_name} ({p_aud.employee_code}) ; mode de secours : {s_alt_mode}.",
                         f"Die externe Prüfung durch {org_s.name} ({org_s.reg_code}) leitet {p_aud.full_name} ({p_aud.employee_code}); Ersatztransport: {s_alt_mode}."),
                ],
                evidence_anchor=p_aud.full_name,
                role="distractor",
            ),
            _make_fact(
                fact_id="f_codes",
                section="notes",
                key_label=_loc(lang, "Internal Sign-off Roster", "Lista de Códigos Internos", "Registro de Códigos Internos", "Liste des Codes Internes", "Interne Prüfkennungen"),
                value_surface=codes_str,
                prose_variants=[
                    _loc(lang, f"Internal sign-off employee codes recorded in order (requester {p_req.full_name}, approver, auditor): {codes_str}.",
                         f"Códigos internos de assinatura em ordem (solicitante {p_req.full_name}, aprovador, auditor): {codes_str}.",
                         f"Códigos internos de aprobación en orden (solicitante {p_req.full_name}, aprobador, auditor): {codes_str}.",
                         f"Codes internes de validation dans l'ordre (demandeur {p_req.full_name}, approbateur, auditeur) : {codes_str}.",
                         f"Interne Freigabecodes in Reihenfolge (Antragsteller {p_req.full_name}, Genehmiger, Prüfer): {codes_str}."),
                ],
                evidence_anchor=codes_str,
            ),
        ]

        i_aud_org = _pick_instr(rng, (
            "Extract the exact legal name of the independent external auditor organization.",
            "Copy the full name of the external audit firm (not the client or vendor).",
        ))
        i_ven_obj = _pick_instr(rng, (
            "Extract an object describing the counterparty vendor representative with keys employee_code, full_name, and organization.",
            "Return the structured vendor contact object attached specifically to the counterparty organization.",
        ))
        i_vdate = _pick_instr(rng, (
            "Extract the date (YYYY-MM-DD) when the counterparty vendor representative signed.",
            "Return the ISO execution date for the vendor representative (not the client approver).",
        ))
        i_mode = _pick_instr(rng, (
            "Select the shipment mode assigned to the counterparty organization (not the backup transport option).",
            "Return the enum value for the counterparty's designated transport mode.",
        ))
        i_roster = _pick_instr(rng, (
            "Return the ordered list of internal sign-off employee codes exactly as listed.",
            "Extract all internal sign-off employee codes in source order.",
        ))

        obj_props = {
            "employee_code": _spec_dict("employee_code", "text", "Employee code of the counterparty vendor representative.", nullable=False),
            "full_name": _spec_dict("full_name", "text", "Full name of the counterparty vendor representative.", nullable=False),
            "organization": _spec_dict("organization", "text", "Legal name of the counterparty organization.", nullable=False),
        }

        targets = [
            SlotTargetSpec(
                field_name="external_auditor_organization",
                field_type="text",
                field_spec=_spec_dict("external_auditor_organization", "text", i_aud_org),
                field_instructions=i_aud_org,
                semantic_skill="multi_entity_attribution",
                semantic_skills=_skills("multi_entity_attribution", lang, "extractive_qa"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=org_s.name,
                evidence_fact_ids=["f_org_s"],
                evidence_anchors=[org_s.name],
                counterfactual_key="external_auditor_organization",
            ),
            SlotTargetSpec(
                field_name="vendor_contact",
                field_type="object",
                field_spec=_spec_dict("vendor_contact", "object", i_ven_obj, properties=obj_props),
                field_instructions=i_ven_obj,
                semantic_skill="nested_object_association",
                semantic_skills=_skills("nested_object_association", lang, "multi_entity_attribution"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value={
                    "employee_code": p_ven.employee_code,
                    "full_name": p_ven.full_name,
                    "organization": org_c.name,
                },
                evidence_fact_ids=["f_org_c"],
                evidence_anchors=[p_ven.full_name, p_ven.employee_code, org_c.name],
                counterfactual_key="vendor_contact",
            ),
            SlotTargetSpec(
                field_name="vendor_signature_date",
                field_type="date",
                field_spec=_spec_dict("vendor_signature_date", "date", i_vdate),
                field_instructions=i_vdate,
                semantic_skill="multi_entity_attribution",
                semantic_skills=_skills("multi_entity_attribution", lang, "competing_dates"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=ev_v.event_date.isoformat(),
                evidence_fact_ids=["f_org_c"],
                evidence_anchors=[s_dv],
                counterfactual_key="vendor_signature_date",
            ),
            SlotTargetSpec(
                field_name="counterparty_shipment_mode",
                field_type="enum",
                field_spec=_spec_dict("counterparty_shipment_mode", "enum", i_mode, enum=ENUM_SETS["shipment_mode"]),
                field_instructions=i_mode,
                semantic_skill="multi_entity_attribution",
                semantic_skills=_skills("multi_entity_attribution", lang, "schema_guided_extraction"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=mode,
                evidence_fact_ids=["f_org_c"],
                evidence_anchors=[s_mode],
                counterfactual_key="counterparty_shipment_mode",
            ),
            SlotTargetSpec(
                field_name="signoff_employee_codes",
                field_type="list",
                field_spec=_spec_dict("signoff_employee_codes", "list", i_roster, items="text", max_items=6, ordered=True),
                field_instructions=i_roster,
                semantic_skill="ordered_unordered_list",
                semantic_skills=_skills("ordered_unordered_list", lang, "multi_entity_attribution"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=list(world.ordered_tags),
                evidence_fact_ids=["f_codes"],
                evidence_anchors=list(world.ordered_tags),
                counterfactual_key="signoff_employee_codes",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=org_c.reg_code,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 4: Authorization, Denial, Negation & Conditional Exceptions
# ---------------------------------------------------------------------------
class AuthorizationNegationConditionalScenario(BaseScenarioProgram):
    family_name = "authorization_negation_conditional"
    supported_types = ("boolean", "enum", "number", "text")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        # Clause 1: Explicit authorization vs explicit denial (no ambiguity)
        direct_approved = rng.random() < 0.45
        # Clause 2: Conditional exception ("Inspection is waived UNLESS payload exceeds threshold_kg")
        threshold_kg = rng.choice([250, 500, 750, 1000])
        exceeds = rng.random() < 0.5
        observed_kg = threshold_kg + rng.choice([45, 120, 210]) if exceeds else threshold_kg - rng.choice([30, 85, 140])
        # Base is inspection_required = False (waived), exception triggers -> True!
        c_direct = DecisionClause("c_direct", "budget_release", base_approved=direct_approved, authority_id=w.people[1].entity_id)
        c_cond = DecisionClause(
            "c_cond",
            "hazmat_inspection",
            base_approved=False,
            has_exception=True,
            exception_triggered=exceeds,
            condition_metric="payload_kg",
            threshold_value=float(threshold_kg),
            observed_value=float(observed_kg),
        )
        w.decisions = [c_direct, c_cond]
        w.enum_states = {
            "approval_verdict": "approved" if direct_approved else "denied",
            "distractor_verdict": "conditional" if direct_approved else "approved",
        }
        w.extra = {"unmentioned_audit_flag": True}
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        lp = LANG_PACKS[lang]
        c_dir, c_cond = world.decisions[:2]
        authority = world.people[1]
        assert c_cond.threshold_value is not None and c_cond.observed_value is not None
        thr = int(c_cond.threshold_value)
        obs = int(c_cond.observed_value)

        dir_word = rng.choice(lp.yes_words if c_dir.effective_decision else lp.no_words)
        verdict_code = "approved" if c_dir.effective_decision else "denied"
        verdict_surf = ENUM_LOCALIZED_SURFACE[verdict_code][lang]
        waive_phrase = rng.choice(lp.waived_phrases)

        s_thr = format_number_locale(thr, lang, decimals=0, use_thousands=True)
        s_obs = format_number_locale(obs, lang, decimals=0, use_thousands=True)

        facts = [
            _make_fact(
                fact_id="f_direct",
                section="clauses",
                key_label=_loc(lang, "Budget Release Decision", "Decisão de Liberação", "Decisión de Liberación", "Décision Budgétaire", "Budgetfreigabe"),
                value_surface=f"{verdict_surf} ({dir_word}) — {authority.full_name}",
                prose_variants=[
                    _loc(lang, f"{authority.role_label} {authority.full_name} formally {dir_word} the budget release request (final status: {verdict_surf}).",
                         f"O {authority.role_label} {authority.full_name} declarou formalmente o pedido como {dir_word} (status final: {verdict_surf}).",
                         f"El {authority.role_label} {authority.full_name} dejó la solicitud formalmente como {dir_word} (estado final: {verdict_surf}).",
                         f"{authority.role_label} {authority.full_name} a formellement indiqué que la demande est {dir_word} (statut final : {verdict_surf}).",
                         f"{authority.role_label} {authority.full_name} hat den Antrag förmlich als {dir_word} beschieden (Endstatus: {verdict_surf})."),
                    _loc(lang, f"Final authorization ruling by {authority.full_name}: budget release is {dir_word} [{verdict_surf}].",
                         f"Decisão final de autorização por {authority.full_name}: liberação de verba {dir_word} [{verdict_surf}].",
                         f"Resolución final de {authority.full_name}: la liberación presupuestaria queda {dir_word} [{verdict_surf}].",
                         f"Décision finale de {authority.full_name} : le déblocage budgétaire est {dir_word} [{verdict_surf}].",
                         f"Endgültige Entscheidung von {authority.full_name}: Budgetfreigabe ist {dir_word} [{verdict_surf}]."),
                ],
                evidence_anchor=verdict_surf,
            ),
            _make_fact(
                fact_id="f_cond_rule",
                section="clauses",
                key_label=_loc(lang, "Secondary Inspection Rule", "Regra de Inspeção Secundária", "Regla de Inspección Secundaria", "Règle d'Inspection Secondaire", "Prüfregel"),
                value_surface=f"{waive_phrase} {lp.unless_word} > {s_thr} kg",
                prose_variants=[
                    _loc(lang, f"Secondary cargo inspection is {waive_phrase} {lp.unless_word} total payload weight strictly exceeds {s_thr} kg, in which case inspection becomes mandatory.",
                         f"A inspeção secundária de carga é {waive_phrase} {lp.unless_word} o peso total exceder estritamente {s_thr} kg, caso em que se torna obrigatória.",
                         f"La inspección secundaria de carga queda {waive_phrase} {lp.unless_word} el peso total supere estrictamente {s_thr} kg, en cuyo caso es obligatoria.",
                         f"L'inspection secondaire du fret est {waive_phrase} {lp.unless_word} la masse totale dépasse strictement {s_thr} kg, auquel cas elle devient obligatoire.",
                         f"Die sekundäre Frachtprüfung ist {waive_phrase}, {lp.unless_word} die Gesamtmasse {s_thr} kg strikt überschreitet; andernfalls ist sie verpflichtend."),
                ],
                evidence_anchor=f"{s_thr} kg",
                role="exception",
            ),
            _make_fact(
                fact_id="f_cond_obs",
                section="metrics",
                key_label=_loc(lang, "Measured Payload Weight", "Peso Medido da Carga", "Peso Medido de Carga", "Masse Mesurée du Fret", "Gemessenes Ladegewicht"),
                value_surface=f"{s_obs} kg",
                prose_variants=[
                    _loc(lang, f"Verified scale ticket recorded actual shipment payload weight at {s_obs} kg.",
                         f"O tíquete de balança verificado registrou peso real da carga em {s_obs} kg.",
                         f"El comprobante de báscula verificado registró un peso real de {s_obs} kg.",
                         f"Le ticket de pesée vérifié indique une masse réelle du chargement de {s_obs} kg.",
                         f"Der geeichte Wiegeschein wies ein tatsächliches Ladegewicht von {s_obs} kg aus."),
                ],
                evidence_anchor=f"{s_obs} kg",
            ),
        ]

        i_auth = _pick_instr(rng, (
            "Return true if the budget release request was approved, false if it was denied or revoked, and null if unstated.",
            "Was the budget release authorized by the approving officer?",
        ))
        i_cond = _pick_instr(rng, (
            "Applying the conditional exception rule and the measured payload weight, return true if secondary cargo inspection is required, or false if it remains waived.",
            "Is secondary cargo inspection mandatory given the stated threshold and measured payload weight?",
        ))
        i_miss_b = _pick_instr(rng, (
            "Return true if diplomatic customs clearance was granted, false if explicitly denied, or null if the document does not address diplomatic customs clearance.",
            "Does the document state whether diplomatic customs clearance was approved?",
        ))
        i_enum = _pick_instr(rng, (
            "Select the exact approval status enum value for the budget release decision.",
            "Return the canonical approval_status verdict for the budget release.",
        ))
        i_weight = _pick_instr(rng, (
            "Extract the actual measured shipment payload weight in kg (not the policy threshold).",
            "Return the verified scale payload weight in kilograms as a JSON number.",
        ))
        i_who = _pick_instr(rng, (
            "Extract the full name of the approving officer who issued the budget release ruling.",
            "Copy the exact name of the officer who ruled on the budget release.",
        ))

        targets = [
            SlotTargetSpec(
                field_name="budget_release_approved",
                field_type="boolean",
                field_spec=_spec_dict("budget_release_approved", "boolean", i_auth),
                field_instructions=i_auth,
                semantic_skill="authorization_denial",
                semantic_skills=_skills("authorization_denial", lang, "boolean_negation"),
                difficulty="medium",
                observability_state="present" if c_dir.effective_decision else "false",
                expected_status="present",
                expected_value=c_dir.effective_decision,
                evidence_fact_ids=["f_direct"],
                evidence_anchors=[verdict_surf],
                counterfactual_key="budget_release_approved",
            ),
            SlotTargetSpec(
                field_name="secondary_inspection_required",
                field_type="boolean",
                field_spec=_spec_dict("secondary_inspection_required", "boolean", i_cond),
                field_instructions=i_cond,
                semantic_skill="exception_conditional",
                semantic_skills=_skills("exception_conditional", lang, "boolean_entailment", "numeric_comparison"),
                difficulty="hard",
                observability_state="present" if c_cond.effective_decision else "false",
                expected_status="present",
                expected_value=c_cond.effective_decision,
                evidence_fact_ids=["f_cond_rule", "f_cond_obs"],
                evidence_anchors=[f"{s_thr} kg", f"{s_obs} kg"],
                counterfactual_key="secondary_inspection_required",
            ),
            SlotTargetSpec(
                field_name="diplomatic_customs_granted",
                field_type="boolean",
                field_spec=_spec_dict("diplomatic_customs_granted", "boolean", i_miss_b),
                field_instructions=i_miss_b,
                semantic_skill="distractor_missingness",
                semantic_skills=_skills("distractor_missingness", lang, "boolean_negation"),
                difficulty="hard",
                observability_state="missing",
                expected_status="missing",
                expected_value=None,
                evidence_fact_ids=[],
                evidence_anchors=[],
                forbidden_surface_markers=["diplomatic", "diplomátic", "diplomatique", "diplomatisch"],
                counterfactual_key="diplomatic_customs_granted",
            ),
            SlotTargetSpec(
                field_name="budget_verdict_status",
                field_type="enum",
                field_spec=_spec_dict("budget_verdict_status", "enum", i_enum, enum=ENUM_SETS["approval_status"]),
                field_instructions=i_enum,
                semantic_skill="authorization_denial",
                semantic_skills=_skills("authorization_denial", lang, "legal_entailment"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=verdict_code,
                evidence_fact_ids=["f_direct"],
                evidence_anchors=[verdict_surf],
                counterfactual_key="budget_verdict_status",
            ),
            SlotTargetSpec(
                field_name="measured_payload_kg",
                field_type="number",
                field_spec=_spec_dict("measured_payload_kg", "number", i_weight, integer=True, unit="kg"),
                field_instructions=i_weight,
                semantic_skill="competing_numbers",
                semantic_skills=_skills("competing_numbers", lang, "numeric_comparison"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=obs,
                evidence_fact_ids=["f_cond_obs"],
                evidence_anchors=[f"{s_obs} kg"],
                counterfactual_key="measured_payload_kg",
            ),
            SlotTargetSpec(
                field_name="approving_officer_name",
                field_type="text",
                field_spec=_spec_dict("approving_officer_name", "text", i_who),
                field_instructions=i_who,
                semantic_skill="multi_entity_attribution",
                semantic_skills=_skills("multi_entity_attribution", lang, "authorization_denial"),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=authority.full_name,
                evidence_fact_ids=["f_direct"],
                evidence_anchors=[authority.full_name],
                counterfactual_key="approving_officer_name",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=f"AUTH-{thr}",
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 5: Distractor Missingness & Non-Collapsing Observability States
# ---------------------------------------------------------------------------
class DistractorMissingnessObservabilityScenario(BaseScenarioProgram):
    """Explicitly exercises ALL 7 observability states without collapsing:
    - training-compatible: `present`, `missing`, `false`, `zero`
    - non-training-compatible (preserved separately): `ambiguous`, `explicit_null`, `explicit_empty`
    """

    family_name = "distractor_missingness_observability"
    supported_types = ("text", "number", "date", "time", "duration", "boolean", "enum", "list", "object")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        # Pick which unsupported observability modes appear in this world
        d_distractor = w.reference_date + dt.timedelta(days=rng.randint(3, 19))
        d_amb_1 = w.reference_date + dt.timedelta(days=rng.randint(20, 35))
        d_amb_2 = d_amb_1 + dt.timedelta(days=rng.randint(4, 12))
        w.extra = {
            "distractor_fee": round(rng.uniform(45.0, 480.0), 2),
            "distractor_date": d_distractor,
            "distractor_time": f"{rng.randint(8, 17):02d}:{rng.choice([0, 15, 30, 45]):02d}",
            "distractor_enum": rng.choice(ENUM_SETS["priority"]),
            "missing_target_type": rng.choice(["text", "date", "time", "duration", "enum", "list", "object"]),
            "amb_date_1": d_amb_1,
            "amb_date_2": d_amb_2,
            "include_unsupported": rng.random() < 0.72,
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        lp = LANG_PACKS[lang]
        s_dist_fee = format_currency_locale(float(world.extra["distractor_fee"]), world.currency, lang, rng.randint(0, 2))
        s_dist_zero = format_currency_locale(0.0, world.currency, lang, rng.randint(0, 2))
        s_dist_date = format_date_locale(world.extra["distractor_date"], lang, rng.randint(0, 4))
        s_amb1 = format_date_locale(world.extra["amb_date_1"], lang, rng.randint(0, 4))
        s_amb2 = format_date_locale(world.extra["amb_date_2"], lang, rng.randint(0, 4))
        s_zero_dur, _ = format_duration_locale(lang=lang, style=rng.randint(0, 2))
        null_phrase = rng.choice(lp.explicit_null_phrases)
        empty_phrase = rng.choice(lp.explicit_empty_phrases)
        dist_time = str(world.extra["distractor_time"])
        dist_enum_s = ENUM_LOCALIZED_SURFACE[str(world.extra["distractor_enum"])][lang]
        miss_type = str(world.extra["missing_target_type"])

        facts = [
            _make_fact(
                fact_id="f_zero_num",
                section="financials",
                key_label=_loc(lang, "Outstanding Surcharge Balance", "Saldo de Sobretaxa", "Saldo de Recargo", "Solde de Surcharge", "Offener Zuschlag"),
                value_surface=f"{s_dist_zero} ({lp.zero_note})",
                prose_variants=[
                    _loc(lang, f"Account reconciliation confirms the outstanding surcharge balance is {s_dist_zero} ({lp.zero_note}), whereas the archival regional transfer fee was {s_dist_fee}.",
                         f"A conciliação confirma que o saldo de sobretaxa é {s_dist_zero} ({lp.zero_note}), enquanto a taxa regional histórica foi {s_dist_fee}.",
                         f"La conciliación confirma un saldo de recargo de {s_dist_zero} ({lp.zero_note}), mientras que la tarifa regional histórica fue {s_dist_fee}.",
                         f"Le rapprochement confirme un solde de surcharge de {s_dist_zero} ({lp.zero_note}), alors que les frais régionaux archivés étaient de {s_dist_fee}.",
                         f"Der Abgleich bestätigt einen offenen Zuschlag von {s_dist_zero} ({lp.zero_note}), während die historische Regionalgebühr {s_dist_fee} betrug."),
                ],
                evidence_anchor=s_dist_zero,
            ),
            _make_fact(
                fact_id="f_zero_dur",
                section="metrics",
                key_label=_loc(lang, "Recorded Outage Downtime", "Tempo de Indisponibilidade", "Tiempo de Inactividad", "Temps d'Arrêt Enregistré", "Erfasste Ausfallzeit"),
                value_surface=s_zero_dur,
                prose_variants=[
                    _loc(lang, f"Telemetry audit measured total service outage downtime as {s_zero_dur} (prior scheduled check: {s_dist_date} at {dist_time}, priority {dist_enum_s}).",
                         f"A auditoria de telemetria registrou indisponibilidade total de {s_zero_dur} (verificação anterior: {s_dist_date} às {dist_time}, prioridade {dist_enum_s}).",
                         f"La auditoría telemétrica midió una inactividad total de {s_zero_dur} (revisión previa: {s_dist_date} a las {dist_time}, prioridad {dist_enum_s}).",
                         f"L'audit télémétrique a mesuré une interruption totale de {s_zero_dur} (contrôle précédent : {s_dist_date} à {dist_time}, priorité {dist_enum_s}).",
                         f"Das Telemetrie-Audit ergab eine Gesamtausfallzeit von {s_zero_dur} (Vorprüfung: {s_dist_date} um {dist_time}, Priorität {dist_enum_s})."),
                ],
                evidence_anchor=s_zero_dur,
            ),
            _make_fact(
                fact_id="f_dist_note",
                section="notes",
                key_label=_loc(lang, "Archival Reference", "Referência de Arquivo", "Referencia de Archivo", "Référence d'Archive", "Archivhinweis"),
                value_surface=lp.not_recorded_distractor,
                prose_variants=[lp.not_recorded_distractor],
                evidence_anchor=lp.not_recorded_distractor,
                role="distractor",
            ),
        ]

        targets: list[SlotTargetSpec] = [
            SlotTargetSpec(
                field_name="outstanding_surcharge_balance",
                field_type="number",
                field_spec=_spec_dict("outstanding_surcharge_balance", "number", "Return the exact outstanding surcharge balance as a JSON number (zero is a valid value, not null).", decimals=2, unit=world.currency),
                field_instructions="Return the exact outstanding surcharge balance as a JSON number (zero is a valid value, not null).",
                semantic_skill="distractor_missingness",
                semantic_skills=_skills("distractor_missingness", lang, "competing_numbers"),
                difficulty="hard",
                observability_state="zero",
                expected_status="present",
                expected_value=0,
                evidence_fact_ids=["f_zero_num"],
                evidence_anchors=[s_dist_zero],
                counterfactual_key="outstanding_surcharge_balance",
            ),
            SlotTargetSpec(
                field_name="outage_downtime_duration",
                field_type="duration",
                field_spec=_spec_dict(
                    "outage_downtime_duration", "duration",
                    "Return the measured service outage downtime as a strict ISO 8601 duration (PT0S for explicit zero).",
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions="Return the measured service outage downtime as a strict ISO 8601 duration (PT0S for explicit zero).",
                semantic_skill="distractor_missingness",
                semantic_skills=_skills("distractor_missingness", lang, "relative_date_interval"),
                difficulty="hard",
                observability_state="zero",
                expected_status="present",
                expected_value="PT0S",
                evidence_fact_ids=["f_zero_dur"],
                evidence_anchors=[s_zero_dur],
                counterfactual_key="outage_downtime_duration",
            ),
        ]

        # Difficult distractor missingness for the chosen field type (plausible distractors exist, requested field absent!)
        missing_specs: dict[str, tuple[str, str, dict[str, Any]]] = {
            "text": (
                "customs_broker_license_id",
                "Extract the customs broker license ID if stated; return null if absent from the document.",
                _spec_dict("customs_broker_license_id", "text", "Extract the customs broker license ID if stated; return null if absent."),
            ),
            "date": (
                "warranty_expiration_date",
                "Extract the hardware warranty expiration date (YYYY-MM-DD), or null if no warranty expiration date is stated.",
                _spec_dict("warranty_expiration_date", "date", "Extract the hardware warranty expiration date (YYYY-MM-DD), or null if absent."),
            ),
            "time": (
                "night_gate_closing_time",
                "Extract the night gate closing time in 24-hour HH:MM format, or null if not stated.",
                _spec_dict("night_gate_closing_time", "time", "Extract the night gate closing time in 24-hour HH:MM format, or null if absent."),
            ),
            "duration": (
                "probation_period_duration",
                "Return the contractual probation period as an ISO 8601 duration, or null if unstated.",
                _spec_dict(
                    "probation_period_duration", "duration",
                    "Return the contractual probation period as an ISO 8601 duration, or null if unstated.",
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
            ),
            "enum": (
                "maritime_triage_level",
                "Select the maritime triage level if specified, or null if not stated in the document.",
                _spec_dict("maritime_triage_level", "enum", "Select the maritime triage level if specified, or null if absent.", enum=ENUM_SETS["triage_level"]),
            ),
            "list": (
                "subcontractor_tax_ids",
                "Return the list of subcontractor tax IDs stated in the document, or null if none are mentioned.",
                _spec_dict("subcontractor_tax_ids", "list", "Return the list of subcontractor tax IDs, or null if absent.", items="text", max_items=6),
            ),
            "object": (
                "escrow_account_holder",
                "Extract the escrow account holder object (account_code, holder_name), or null if no escrow account is mentioned.",
                _spec_dict(
                    "escrow_account_holder", "object",
                    "Extract the escrow account holder object, or null if absent.",
                    properties={
                        "account_code": _spec_dict("account_code", "text", "Escrow account code.", nullable=False),
                        "holder_name": _spec_dict("holder_name", "text", "Escrow holder full name.", nullable=False),
                    },
                ),
            ),
        }
        m_name, m_instr, m_spec = missing_specs[miss_type]
        targets.append(
            SlotTargetSpec(
                field_name=m_name,
                field_type=miss_type,
                field_spec=m_spec,
                field_instructions=m_instr,
                semantic_skill="distractor_missingness",
                semantic_skills=_skills("distractor_missingness", lang),
                difficulty="hard",
                observability_state="missing",
                expected_status="missing",
                expected_value=None,
                evidence_fact_ids=[],
                evidence_anchors=[],
                forbidden_surface_markers=["escrow", "probation", "broker license", "warranty expiration", "night gate", "maritime triage", "subcontractor tax"],
                counterfactual_key=m_name,
            )
        )

        # Separately preserved unsupported observability states (training_compatible=False -> unsupported_states.jsonl!)
        if world.extra.get("include_unsupported", True):
            facts.extend(
                [
                    _make_fact(
                        fact_id="f_explicit_null",
                        section="notes",
                        key_label=_loc(lang, "Secondary Guarantor", "Fiador Secundário", "Garante Secundario", "Garant Secondaire", "Zweitbürge"),
                        value_surface=null_phrase,
                        prose_variants=[
                            _loc(lang, f"Secondary guarantor field is explicitly marked as: {null_phrase}.",
                                 f"O campo de fiador secundário está explicitamente marcado como: {null_phrase}.",
                                 f"El campo de garante secundario figura explícitamente como: {null_phrase}.",
                                 f"Le champ garant secondaire est explicitement renseigné comme : {null_phrase}.",
                                 f"Das Feld Zweitbürge ist ausdrücklich gekennzeichnet als: {null_phrase}."),
                        ],
                        evidence_anchor=null_phrase,
                        role="null_marker",
                    ),
                    _make_fact(
                        fact_id="f_explicit_empty",
                        section="notes",
                        key_label=_loc(lang, "Recorded Exceptions List", "Lista de Exceções Registradas", "Lista de Excepciones Registradas", "Liste des Exceptions Enregistrées", "Erfasste Ausnahmen"),
                        value_surface=empty_phrase,
                        prose_variants=[
                            _loc(lang, f"Recorded compliance exceptions list: {empty_phrase}.",
                                 f"Lista de exceções de conformidade registradas: {empty_phrase}.",
                                 f"Lista de excepciones de cumplimiento registradas: {empty_phrase}.",
                                 f"Liste des exceptions de conformité enregistrées : {empty_phrase}.",
                                 f"Liste der erfassten Abweichungen: {empty_phrase}."),
                        ],
                        evidence_anchor=empty_phrase,
                        role="empty_marker",
                    ),
                    _make_fact(
                        fact_id="f_ambiguous",
                        section="notes",
                        key_label=_loc(lang, "Conflicting Renewal Date Entries", "Datas Conflitantes de Renovação", "Fechas Conflictivas de Renovación", "Dates Conflictuelles de Renouvellement", "Widersprüchliche Verlängerungsdaten"),
                        value_surface=f"{lp.ambiguous_intro} {s_amb1} vs {s_amb2}",
                        prose_variants=[
                            _loc(lang, f"{lp.ambiguous_intro} Section A lists renewal date {s_amb1} while Section B lists {s_amb2} with equal rank and no supersession clause.",
                                 f"{lp.ambiguous_intro} A Seção A informa renovação em {s_amb1} enquanto a Seção B informa {s_amb2} sem hierarquia ou cláusula de precedência.",
                                 f"{lp.ambiguous_intro} La Sección A indica renovación el {s_amb1} y la Sección B indica {s_amb2} con igual rango sin cláusula de precedencia.",
                                 f"{lp.ambiguous_intro} La Section A mentionne le {s_amb1} tandis que la Section B indique le {s_amb2} sans hiérarchie ni clause de priorité.",
                                 f"{lp.ambiguous_intro} Abschnitt A nennt den {s_amb1}, während Abschnitt B gleichrangig den {s_amb2} ohne Vorrangregel nennt."),
                        ],
                        evidence_anchor=s_amb1,
                        role="ambiguous_conflict",
                    ),
                ]
            )
            targets.extend(
                [
                    SlotTargetSpec(
                        field_name="secondary_guarantor_name",
                        field_type="text",
                        field_spec=_spec_dict("secondary_guarantor_name", "text", "Extract the secondary guarantor name."),
                        field_instructions="Extract the secondary guarantor name.",
                        semantic_skill="distractor_missingness",
                        semantic_skills=_skills("distractor_missingness", lang),
                        difficulty="hard",
                        observability_state="explicit_null",
                        expected_status="explicit_null",
                        expected_value=None,
                        evidence_fact_ids=["f_explicit_null"],
                        evidence_anchors=[null_phrase],
                    ),
                    SlotTargetSpec(
                        field_name="recorded_compliance_exceptions",
                        field_type="list",
                        field_spec=_spec_dict("recorded_compliance_exceptions", "list", "Return the recorded compliance exceptions list.", items="text", max_items=6),
                        field_instructions="Return the recorded compliance exceptions list.",
                        semantic_skill="distractor_missingness",
                        semantic_skills=_skills("distractor_missingness", lang),
                        difficulty="hard",
                        observability_state="explicit_empty",
                        expected_status="empty",
                        expected_value=[],
                        evidence_fact_ids=["f_explicit_empty"],
                        evidence_anchors=[empty_phrase],
                    ),
                    SlotTargetSpec(
                        field_name="renewal_date_unresolved",
                        field_type="date",
                        field_spec=_spec_dict("renewal_date_unresolved", "date", "Extract the binding renewal date in YYYY-MM-DD format."),
                        field_instructions="Extract the binding renewal date in YYYY-MM-DD format.",
                        semantic_skill="competing_dates",
                        semantic_skills=_skills("competing_dates", lang, "distractor_missingness"),
                        difficulty="hard",
                        observability_state="ambiguous",
                        expected_status="ambiguous",
                        expected_value=None,
                        evidence_fact_ids=["f_ambiguous"],
                        evidence_anchors=[s_amb1, s_amb2],
                    ),
                ]
            )

        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=f"OBS-{miss_type.upper()}",
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 6: Unit Conversions & Competing Numerical Candidates
# ---------------------------------------------------------------------------
class UnitConversionCompetingNumbersScenario(BaseScenarioProgram):
    family_name = "unit_conversion_competing_numbers"
    supported_types = ("number", "duration", "text", "boolean")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        # Exact unit conversion 1: grams -> kg (exact 2 decimals)
        grams = rng.choice([1250, 2400, 3750, 4800, 6500, 8250, 12500])
        kg_val = round(grams / 1000.0, 3)
        # Exact unit conversion 2: hours -> days (exact integer)
        sla_days = rng.choice([2, 3, 4, 5, 7, 10])
        sla_hours = sla_days * 24
        # Competing financial figures: gross, discount, tax, net
        gross = round(rng.uniform(2000.0, 14000.0), 2)
        discount = round(rng.choice([0.0, 150.0, 275.5, 420.0]), 2)
        tax = round((gross - discount) * 0.10, 2)
        net = round(gross - discount + tax, 2)
        prior_yr = round(net * rng.uniform(0.8, 1.25), 2)
        w.measurements = [
            NumericMeasurement("m_mass", "Net Mass", grams, "g", kg_val, "kg", decimals=3),
            NumericMeasurement("m_sla", "SLA Window", sla_hours, "hours", sla_days, "days", decimals=0),
            NumericMeasurement("m_gross", "Gross Subtotal", gross, w.currency, gross, w.currency, decimals=2, is_distractor=True),
            NumericMeasurement("m_disc", "Discount", discount, w.currency, discount, w.currency, decimals=2, is_zero=(discount == 0.0)),
            NumericMeasurement("m_net", "Net Payable", net, w.currency, net, w.currency, decimals=2),
            NumericMeasurement("m_prior", "Prior Year Total", prior_yr, w.currency, prior_yr, w.currency, decimals=2, is_distractor=True),
        ]
        w.extra = {"tax": tax, "batch_code": f"BCH-{rng.randint(1000, 9999)}"}
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        m_mass, m_sla, m_gross, m_disc, m_net, m_prior = world.measurements[:6]
        tax = float(world.extra["tax"])
        batch_code = str(world.extra["batch_code"])

        s_g = format_number_locale(int(m_mass.raw_value), lang, decimals=0, use_thousands=True)
        s_gross = format_currency_locale(float(m_gross.raw_value), world.currency, lang, rng.randint(0, 2))
        s_disc = format_currency_locale(float(m_disc.raw_value), world.currency, lang, rng.randint(0, 2))
        s_tax = format_currency_locale(tax, world.currency, lang, rng.randint(0, 2))
        s_net = format_currency_locale(float(m_net.raw_value), world.currency, lang, rng.randint(0, 2))
        s_prior = format_currency_locale(float(m_prior.raw_value), world.currency, lang, rng.randint(0, 2))
        s_hrs = f"{int(m_sla.raw_value)} " + _loc(lang, "hours", "horas", "horas", "heures", "Stunden")

        facts = [
            _make_fact(
                fact_id="f_mass",
                section="metrics",
                key_label=_loc(lang, "Container Net Mass", "Massa Líquida", "Masa Neta", "Masse Nette", "Nettomasse"),
                value_surface=f"{s_g} g (batch {batch_code})",
                prose_variants=[
                    _loc(lang, f"Calibration sheet for batch {batch_code} reports a net sample mass of {s_g} g (convert to kilograms when reporting in kg).",
                         f"A ficha de calibração do lote {batch_code} informa massa líquida de {s_g} g (converter para quilogramas quando solicitado em kg).",
                         f"La ficha de calibración del lote {batch_code} reporta una masa neta de {s_g} g (convertir a kilogramos si se solicita en kg).",
                         f"La fiche d'étalonnage du lot {batch_code} indique une masse nette de {s_g} g (convertir en kilogrammes pour un rapport en kg).",
                         f"Das Kalibrierblatt für Charge {batch_code} weist eine Nettomasse von {s_g} g aus (bei Angabe in kg umrechnen)."),
                ],
                evidence_anchor=f"{s_g} g",
            ),
            _make_fact(
                fact_id="f_sla",
                section="metrics",
                key_label=_loc(lang, "Response SLA Window", "Janela de SLA", "Ventana SLA", "Délai SLA", "SLA-Fenster"),
                value_surface=s_hrs,
                prose_variants=[
                    _loc(lang, f"Contractual escalation window is fixed at {s_hrs} (report in whole days when days are requested).",
                         f"A janela contratual de escalonamento é de {s_hrs} (informar em dias inteiros quando solicitado em dias).",
                         f"La ventana contractual de escalamiento es de {s_hrs} (informar en días completos cuando se solicite en días).",
                         f"La fenêtre contractuelle d'escalade est fixée à {s_hrs} (exprimer en jours entiers si demandé en jours).",
                         f"Das vertragliche Eskalationsfenster beträgt {s_hrs} (bei Anforderung in ganzen Tagen umrechnen)."),
                ],
                evidence_anchor=s_hrs,
            ),
            _make_fact(
                fact_id="f_fin",
                section="financials",
                key_label=_loc(lang, "Billing Summary", "Resumo de Faturamento", "Resumen de Facturación", "Récapitulatif Financier", "Abrechnungsübersicht"),
                value_surface=f"Gross: {s_gross} | Discount: {s_disc} | Tax: {s_tax} | Net Payable: {s_net} (Prior Year: {s_prior})",
                prose_variants=[
                    _loc(lang, f"Financial reconciliation lists gross charges of {s_gross}, promotional discount of {s_disc}, tax of {s_tax}, and final net payable amount of {s_net} (compared with prior-year total {s_prior}).",
                         f"O demonstrativo lista valor bruto de {s_gross}, desconto de {s_disc}, imposto de {s_tax} e valor líquido a pagar de {s_net} (frente ao total anterior de {s_prior}).",
                         f"La conciliación detalla importe bruto de {s_gross}, descuento de {s_disc}, impuestos de {s_tax} e importe neto a pagar de {s_net} (frente al total previo de {s_prior}).",
                         f"Le relevé indique un montant brut de {s_gross}, une remise de {s_disc}, une taxe de {s_tax} et un net à payer de {s_net} (contre {s_prior} l'an dernier).",
                         f"Die Abrechnung nennt einen Bruttobetrag von {s_gross}, Rabatt von {s_disc}, Steuer von {s_tax} und den fälligen Nettobetrag von {s_net} (Vorjahr: {s_prior})."),
                ],
                evidence_anchor=s_net,
            ),
        ]

        i_kg = _pick_instr(rng, (
            "Convert the recorded net sample mass from grams to kilograms and return as a JSON number.",
            "Return the container net mass in kg (converting from grams).",
        ))
        i_net = _pick_instr(rng, (
            f"Extract the final net payable amount in {world.currency} (ignoring gross, tax, and prior-year totals).",
            f"Return the net payable balance in {world.currency} as a JSON number.",
        ))
        i_disc = _pick_instr(rng, (
            f"Extract the promotional discount amount in {world.currency} as a JSON number (return 0 if zero).",
            f"Return the discount amount in {world.currency}; zero is a valid numeric value.",
        ))
        i_slad = _pick_instr(rng, (
            "Convert the escalation SLA window from hours to whole days (integer).",
            "Return the response SLA duration in whole days.",
        ))
        i_has_disc = _pick_instr(rng, (
            "Return true if a non-zero promotional discount was applied, or false if the discount is zero.",
            "Was a positive promotional discount granted on this billing summary?",
        ))
        i_bch = _pick_instr(rng, (
            "Extract the calibration batch code.",
            "Copy the exact batch identifier from the calibration sheet.",
        ))

        has_disc = float(m_disc.raw_value) > 0.0
        targets = [
            SlotTargetSpec(
                field_name="net_mass_kg",
                field_type="number",
                field_spec=_spec_dict("net_mass_kg", "number", i_kg, unit="kg", decimals=3),
                field_instructions=i_kg,
                semantic_skill="unit_quantity_conversion",
                semantic_skills=_skills("unit_quantity_conversion", lang, "numeric_computation", "locale_formatting"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=float(m_mass.target_value),
                evidence_fact_ids=["f_mass"],
                evidence_anchors=[f"{s_g} g"],
                counterfactual_key="net_mass_kg",
            ),
            SlotTargetSpec(
                field_name="net_payable_amount",
                field_type="number",
                field_spec=_spec_dict("net_payable_amount", "number", i_net, unit=world.currency, decimals=2),
                field_instructions=i_net,
                semantic_skill="competing_numbers",
                semantic_skills=_skills("competing_numbers", lang, "locale_formatting"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=float(m_net.target_value),
                evidence_fact_ids=["f_fin"],
                evidence_anchors=[s_net],
                counterfactual_key="net_payable_amount",
            ),
            SlotTargetSpec(
                field_name="promotional_discount_amount",
                field_type="number",
                field_spec=_spec_dict("promotional_discount_amount", "number", i_disc, unit=world.currency, decimals=2),
                field_instructions=i_disc,
                semantic_skill="competing_numbers",
                semantic_skills=_skills("competing_numbers", lang, "locale_formatting"),
                difficulty="medium",
                observability_state="zero" if not has_disc else "present",
                expected_status="present",
                expected_value=0 if not has_disc else float(m_disc.target_value),
                evidence_fact_ids=["f_fin"],
                evidence_anchors=[s_disc],
                counterfactual_key="promotional_discount_amount",
            ),
            SlotTargetSpec(
                field_name="escalation_sla_days",
                field_type="duration",
                field_spec=_spec_dict(
                    "escalation_sla_days", "duration", i_slad, unit="days", integer=True,
                    constraints={"duration_contract": {"representation": "numeric", "unit": "days", "integer": True}},
                ),
                field_instructions=i_slad,
                semantic_skill="unit_quantity_conversion",
                semantic_skills=_skills("unit_quantity_conversion", lang, "numeric_computation"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=int(m_sla.target_value),
                evidence_fact_ids=["f_sla"],
                evidence_anchors=[s_hrs],
                counterfactual_key="escalation_sla_days",
            ),
            SlotTargetSpec(
                field_name="discount_applied",
                field_type="boolean",
                field_spec=_spec_dict("discount_applied", "boolean", i_has_disc),
                field_instructions=i_has_disc,
                semantic_skill="numeric_comparison",
                semantic_skills=_skills("numeric_comparison", lang, "boolean_entailment"),
                difficulty="medium",
                observability_state="present" if has_disc else "false",
                expected_status="present",
                expected_value=has_disc,
                evidence_fact_ids=["f_fin"],
                evidence_anchors=[s_disc],
                counterfactual_key="discount_applied",
            ),
            SlotTargetSpec(
                field_name="calibration_batch_code",
                field_type="text",
                field_spec=_spec_dict("calibration_batch_code", "text", i_bch),
                field_instructions=i_bch,
                semantic_skill="extractive_qa",
                semantic_skills=_skills("extractive_qa", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=batch_code,
                evidence_fact_ids=["f_mass"],
                evidence_anchors=[batch_code],
                counterfactual_key="calibration_batch_code",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=batch_code,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 7: 24h Wall-Clock Times, UTC Offsets & Shift Schedules
# ---------------------------------------------------------------------------
class TimeScheduleShiftScenario(BaseScenarioProgram):
    family_name = "time_schedule_shift"
    supported_types = ("time", "duration", "date", "enum")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        start_h = rng.randint(6, 15)
        start_m = rng.choice([0, 15, 30, 45])
        dur_h = rng.choice([1, 2, 3, 4])
        dur_m = rng.choice([0, 15, 30, 45])
        total_min = start_h * 60 + start_m + dur_h * 60 + dur_m
        end_h = (total_min // 60) % 24
        end_m = total_min % 60
        cutoff_h = rng.randint(17, 22)
        cutoff_m = rng.choice([0, 5, 20, 35, 50])
        cutoff_s = rng.choice([None, 0, 15, 30])
        tz = rng.choice([None, "+00:00", "+02:00", "-03:00", "-05:00"])
        shift_enum = rng.choice(ENUM_SETS["shift_window"])
        ev_date = w.reference_date + dt.timedelta(days=rng.randint(1, 12))

        w.extra = {
            "start_h": start_h, "start_m": start_m,
            "end_h": end_h, "end_m": end_m,
            "dur_h": dur_h, "dur_m": dur_m,
            "cutoff_h": cutoff_h, "cutoff_m": cutoff_m, "cutoff_s": cutoff_s, "tz": tz,
            "shift_enum": shift_enum, "ev_date": ev_date,
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        ex = world.extra
        s_start, can_start = format_time_locale(ex["start_h"], ex["start_m"], None, None, lang, rng.randint(0, 3))
        s_end, can_end = format_time_locale(ex["end_h"], ex["end_m"], None, None, lang, rng.randint(0, 3))
        s_cut, can_cut = format_time_locale(ex["cutoff_h"], ex["cutoff_m"], ex["cutoff_s"], ex["tz"], lang, rng.randint(0, 3))
        s_dur, iso_dur = format_duration_locale(hours=ex["dur_h"], minutes=ex["dur_m"], lang=lang, style=rng.randint(0, 3))
        s_evd = format_date_locale(ex["ev_date"], lang, rng.randint(0, 4))
        s_shift = ENUM_LOCALIZED_SURFACE[str(ex["shift_enum"])][lang]

        facts = [
            _make_fact(
                fact_id="f_win",
                section="timeline",
                key_label=_loc(lang, "Maintenance Window", "Janela de Manutenção", "Ventana de Mantenimiento", "Fenêtre de Maintenance", "Wartungsfenster"),
                value_surface=f"{s_evd}: {s_start} – {s_end} ({s_dur}; {s_shift})",
                prose_variants=[
                    _loc(lang, f"Planned maintenance on {s_evd} begins at {s_start} and concludes at {s_end}, lasting {s_dur} during the {s_shift}.",
                         f"A manutenção programada em {s_evd} inicia às {s_start} e encerra às {s_end}, com duração de {s_dur} no {s_shift}.",
                         f"El mantenimiento programado el {s_evd} comienza a las {s_start} y finaliza a las {s_end}, con duración de {s_dur} en el {s_shift}.",
                         f"La maintenance prévue le {s_evd} débute à {s_start} et se termine à {s_end}, pour une durée de {s_dur} ({s_shift}).",
                         f"Die geplante Wartung am {s_evd} beginnt um {s_start} und endet um {s_end} (Dauer: {s_dur}, {s_shift})."),
                ],
                evidence_anchor=s_start,
            ),
            _make_fact(
                fact_id="f_cut",
                section="timeline",
                key_label=_loc(lang, "Final Dispatch Cutoff Time", "Horário Limite de Despacho", "Hora Límite de Despacho", "Heure Limite d'Expédition", "Letzte Versandfrist"),
                value_surface=s_cut,
                prose_variants=[
                    _loc(lang, f"Hard dispatch cutoff timestamp is strictly {s_cut}; submissions after {s_cut} roll to the next day.",
                         f"O horário limite definitivo de despacho é {s_cut}; envios após {s_cut} passam para o dia seguinte.",
                         f"La hora límite estricta de despacho es {s_cut}; los envíos posteriores a {s_cut} pasan al día siguiente.",
                         f"L'heure limite stricte d'expédition est fixée à {s_cut} ; tout envoi après {s_cut} est reporté au lendemain.",
                         f"Die strikte Versand-Schlusszeit ist {s_cut}; Eingänge nach {s_cut} werden auf den Folgetag verschoben."),
                ],
                evidence_anchor=s_cut,
            ),
        ]

        i_start = _pick_instr(rng, (
            "Extract the planned maintenance start time in 24-hour HH:MM format.",
            "Return the maintenance opening wall-clock time as 24-hour HH:MM.",
        ))
        i_cut = _pick_instr(rng, (
            "Extract the exact dispatch cutoff time in 24-hour format, preserving any stated seconds and UTC offset.",
            "Return the hard dispatch cutoff timestamp as 24-hour HH:MM[:SS][±HH:MM].",
        ))
        i_end = _pick_instr(rng, (
            "Extract the maintenance conclusion time in 24-hour HH:MM format.",
            "Return the end time of the planned maintenance window in 24-hour HH:MM.",
        ))
        i_dur = _pick_instr(rng, (
            "Extract the maintenance window duration as a strict ISO 8601 duration string.",
            "Return the duration of the planned maintenance window in ISO 8601 format.",
        ))
        i_date = _pick_instr(rng, (
            "Extract the scheduled maintenance date in YYYY-MM-DD format.",
            "Return the ISO date of the planned maintenance window.",
        ))
        i_shift = _pick_instr(rng, (
            "Select the assigned shift window enum value for the planned maintenance.",
            "Return the shift_window classification for this maintenance event.",
        ))

        targets = [
            SlotTargetSpec(
                field_name="maintenance_start_time",
                field_type="time",
                field_spec=_spec_dict("maintenance_start_time", "time", i_start),
                field_instructions=i_start,
                semantic_skill="temporal_relation",
                semantic_skills=_skills("temporal_relation", lang, "locale_formatting"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=can_start,
                evidence_fact_ids=["f_win"],
                evidence_anchors=[s_start],
                counterfactual_key="maintenance_start_time",
            ),
            SlotTargetSpec(
                field_name="dispatch_cutoff_time",
                field_type="time",
                field_spec=_spec_dict("dispatch_cutoff_time", "time", i_cut),
                field_instructions=i_cut,
                semantic_skill="temporal_relation",
                semantic_skills=_skills("temporal_relation", lang, "locale_formatting"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=can_cut,
                evidence_fact_ids=["f_cut"],
                evidence_anchors=[s_cut],
                counterfactual_key="dispatch_cutoff_time",
            ),
            SlotTargetSpec(
                field_name="maintenance_end_time",
                field_type="time",
                field_spec=_spec_dict("maintenance_end_time", "time", i_end),
                field_instructions=i_end,
                semantic_skill="earlier_later_event",
                semantic_skills=_skills("earlier_later_event", lang, "temporal_relation"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=can_end,
                evidence_fact_ids=["f_win"],
                evidence_anchors=[s_end],
                counterfactual_key="maintenance_end_time",
            ),
            SlotTargetSpec(
                field_name="maintenance_duration",
                field_type="duration",
                field_spec=_spec_dict(
                    "maintenance_duration", "duration", i_dur,
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions=i_dur,
                semantic_skill="relative_date_interval",
                semantic_skills=_skills("relative_date_interval", lang, "temporal_relation"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=iso_dur,
                evidence_fact_ids=["f_win"],
                evidence_anchors=[s_dur],
                counterfactual_key="maintenance_duration",
            ),
            SlotTargetSpec(
                field_name="maintenance_date",
                field_type="date",
                field_spec=_spec_dict("maintenance_date", "date", i_date),
                field_instructions=i_date,
                semantic_skill="temporal_relation",
                semantic_skills=_skills("temporal_relation", lang, "locale_formatting"),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=ex["ev_date"].isoformat(),
                evidence_fact_ids=["f_win"],
                evidence_anchors=[s_evd],
                counterfactual_key="maintenance_date",
            ),
            SlotTargetSpec(
                field_name="assigned_shift_window",
                field_type="enum",
                field_spec=_spec_dict("assigned_shift_window", "enum", i_shift, enum=ENUM_SETS["shift_window"]),
                field_instructions=i_shift,
                semantic_skill="schema_guided_extraction",
                semantic_skills=_skills("schema_guided_extraction", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=str(ex["shift_enum"]),
                evidence_fact_ids=["f_win"],
                evidence_anchors=[s_shift],
                counterfactual_key="assigned_shift_window",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=can_cut,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 8: Line-Item Financial & Product-Price-Quantity Association
# ---------------------------------------------------------------------------
class LineItemFinancialAssociationScenario(BaseScenarioProgram):
    family_name = "line_item_financial_association"
    supported_types = ("object", "list", "number", "text")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        chosen = rng.sample(list(PRODUCT_CATALOG), k=rng.randint(3, 4))
        items: list[ProductItem] = []
        for idx, prod in enumerate(chosen):
            sku = f"SKU-{prod['code']}{rng.randint(100, 999)}"
            qty = rng.randint(2, 24)
            unit_p = round(rng.uniform(18.5, 420.0), 2)
            items.append(
                ProductItem(
                    sku=sku,
                    name=localize_product_name(prod, lang),
                    category=prod["category"],
                    quantity=qty,
                    unit="units",
                    unit_price=unit_p,
                )
            )
        w.items = items
        w.extra = {"target_idx": rng.randint(0, len(items) - 1)}
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        t_idx = int(world.extra["target_idx"]) % len(world.items)
        target_item = world.items[t_idx]
        grand_total = round(sum(it.gross_subtotal for it in world.items), 2)

        facts: list[FactAtom] = []
        table_rows: list[dict[str, str]] = []
        for idx, it in enumerate(world.items):
            s_up = format_currency_locale(it.unit_price, world.currency, lang, rng.randint(0, 2))
            s_sub = format_currency_locale(it.gross_subtotal, world.currency, lang, rng.randint(0, 2))
            table_rows.append(
                {
                    "SKU": it.sku,
                    "Item": it.name,
                    "Qty": str(it.quantity),
                    "Unit Price": s_up,
                    "Subtotal": s_sub,
                }
            )
            facts.append(
                _make_fact(
                    fact_id=f"f_item_{idx}",
                    section="items",
                    key_label=f"Line {idx + 1} ({it.sku})",
                    value_surface=f"{it.name} | SKU: {it.sku} | Qty: {it.quantity} | Unit: {s_up} | Line Total: {s_sub}",
                    prose_variants=[
                        _loc(lang, f"Line item {it.sku} ({it.name}): quantity {it.quantity}, unit price {s_up}, line subtotal {s_sub}.",
                             f"Item {it.sku} ({it.name}): quantidade {it.quantity}, preço unitário {s_up}, subtotal {s_sub}.",
                             f"Partida {it.sku} ({it.name}): cantidad {it.quantity}, precio unitario {s_up}, subtotal {s_sub}.",
                             f"Ligne {it.sku} ({it.name}) : quantité {it.quantity}, prix unitaire {s_up}, sous-total {s_sub}.",
                             f"Position {it.sku} ({it.name}): Menge {it.quantity}, Einzelpreis {s_up}, Zwischensumme {s_sub}."),
                    ],
                    evidence_anchor=it.sku,
                    role="primary" if idx == t_idx else "distractor",
                )
            )

        s_grand = format_currency_locale(grand_total, world.currency, lang, rng.randint(0, 2))
        facts.append(
            _make_fact(
                fact_id="f_grand",
                section="financials",
                key_label=_loc(lang, "Order Grand Total", "Total Geral do Pedido", "Total General del Pedido", "Total Général de la Commande", "Gesamtbetrag"),
                value_surface=s_grand,
                prose_variants=[
                    _loc(lang, f"Combined invoice grand total across all {len(world.items)} line items equals {s_grand}.",
                         f"O total geral combinado de todos os {len(world.items)} itens corresponde a {s_grand}.",
                         f"El total general combinado de las {len(world.items)} partidas asciende a {s_grand}.",
                         f"Le total général cumulé des {len(world.items)} lignes s'élève à {s_grand}.",
                         f"Der kombinierte Gesamtbetrag über alle {len(world.items)} Positionen beträgt {s_grand}."),
                ],
                evidence_anchor=s_grand,
            )
        )

        i_obj = _pick_instr(rng, (
            f"Extract the line item object for {target_item.sku} containing quantity, sku, subtotal, and unit_price.",
            f"Return the structured line-item association for product SKU {target_item.sku}.",
        ))
        i_skus = _pick_instr(rng, (
            "Return the ordered list of all product SKU codes appearing in the line items.",
            "Extract every SKU code from the order in exact source order.",
        ))
        i_tot = _pick_instr(rng, (
            f"Extract the order grand total in {world.currency} as a JSON number.",
            f"Return the combined grand total across all line items in {world.currency}.",
        ))
        i_name = _pick_instr(rng, (
            f"Extract the exact product description associated with SKU {target_item.sku}.",
            f"Copy the item name attached to {target_item.sku}.",
        ))

        line_props = {
            "quantity": _spec_dict("quantity", "number", "Ordered integer quantity for this SKU.", nullable=False, integer=True),
            "sku": _spec_dict("sku", "text", "Exact SKU identifier.", nullable=False),
            "subtotal": _spec_dict("subtotal", "number", "Line subtotal in document currency.", nullable=False, decimals=2),
            "unit_price": _spec_dict("unit_price", "number", "Unit price in document currency.", nullable=False, decimals=2),
        }

        targets = [
            SlotTargetSpec(
                field_name="target_line_item",
                field_type="object",
                field_spec=_spec_dict("target_line_item", "object", i_obj, properties=line_props),
                field_instructions=i_obj,
                semantic_skill="line_item_association",
                semantic_skills=_skills("line_item_association", lang, "receipt_line_item", "nested_object_association"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value={
                    "quantity": target_item.quantity,
                    "sku": target_item.sku,
                    "subtotal": target_item.gross_subtotal,
                    "unit_price": target_item.unit_price,
                },
                evidence_fact_ids=[f"f_item_{t_idx}"],
                evidence_anchors=[target_item.sku],
                counterfactual_key="target_line_item",
            ),
            SlotTargetSpec(
                field_name="ordered_sku_list",
                field_type="list",
                field_spec=_spec_dict("ordered_sku_list", "list", i_skus, items="text", max_items=8, ordered=True),
                field_instructions=i_skus,
                semantic_skill="ordered_unordered_list",
                semantic_skills=_skills("ordered_unordered_list", lang, "line_item_association"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=[it.sku for it in world.items],
                evidence_fact_ids=[f"f_item_{i}" for i in range(len(world.items))],
                evidence_anchors=[it.sku for it in world.items],
                counterfactual_key="ordered_sku_list",
            ),
            SlotTargetSpec(
                field_name="order_grand_total",
                field_type="number",
                field_spec=_spec_dict("order_grand_total", "number", i_tot, unit=world.currency, decimals=2),
                field_instructions=i_tot,
                semantic_skill="receipt_line_item",
                semantic_skills=_skills("receipt_line_item", lang, "competing_numbers", "locale_formatting"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=grand_total,
                evidence_fact_ids=["f_grand"],
                evidence_anchors=[s_grand],
                counterfactual_key="order_grand_total",
            ),
            SlotTargetSpec(
                field_name="target_sku_description",
                field_type="text",
                field_spec=_spec_dict("target_sku_description", "text", i_name),
                field_instructions=i_name,
                semantic_skill="line_item_association",
                semantic_skills=_skills("line_item_association", lang, "extractive_qa"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=target_item.name,
                evidence_fact_ids=[f"f_item_{t_idx}"],
                evidence_anchors=[target_item.name],
                counterfactual_key="target_sku_description",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=target_item.sku,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
            extra_table_rows=table_rows,
        )


# ---------------------------------------------------------------------------
# Scenario 9: Ordered & Unordered Multi-Item Lists with Repeated Entities
# ---------------------------------------------------------------------------
class OrderedRepeatedListTrackingScenario(BaseScenarioProgram):
    family_name = "ordered_repeated_list_tracking"
    supported_types = ("list", "number", "text", "enum")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        base_zones = [f"ZONE-{c}{rng.randint(1, 9)}" for c in rng.sample(["A", "B", "C", "D", "E", "F"], k=3)]
        # Deliberately include a repeated checkpoint to test preserving duplicates in source order!
        repeated_zone = base_zones[0]
        seq = [base_zones[0], base_zones[1], repeated_zone, base_zones[2]]
        if rng.random() < 0.45:
            seq.append(base_zones[1])
        readings = [rng.randint(12, 95) for _ in range(rng.randint(3, 5))]
        w.ordered_tags = seq
        w.extra = {
            "readings": readings,
            "priority": rng.choice(ENUM_SETS["priority"]),
            "route_id": f"RT-{rng.randint(100, 999)}",
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        seq = list(world.ordered_tags)
        readings: list[int] = list(world.extra["readings"])
        prio = str(world.extra["priority"])
        route_id = str(world.extra["route_id"])
        s_prio = ENUM_LOCALIZED_SURFACE[prio][lang]

        seq_str = " -> ".join(seq)
        read_str = ", ".join(str(x) for x in readings)

        facts = [
            _make_fact(
                fact_id="f_seq",
                section="items",
                key_label=_loc(lang, "Inspection Checkpoint Sequence", "Sequência de Pontos de Controle", "Secuencia de Puntos de Control", "Séquence des Points de Contrôle", "Prüfpunktfolge"),
                value_surface=f"{route_id}: {seq_str}",
                prose_variants=[
                    _loc(lang, f"Route {route_id} traversed checkpoints in exact chronological order (including repeat visits): {seq_str}.",
                         f"A rota {route_id} percorreu os pontos de controle na ordem exata (incluindo revisitas): {seq_str}.",
                         f"La ruta {route_id} recorrió los puntos de control en orden cronológico exacto (incluidas repeticiones): {seq_str}.",
                         f"L'itinéraire {route_id} a parcouru les points de contrôle dans l'ordre exact (visites répétées incluses) : {seq_str}.",
                         f"Route {route_id} durchlief die Prüfpunkte in exakter Reihenfolge (einschließlich Wiederholungen): {seq_str}."),
                ],
                evidence_anchor=seq_str,
            ),
            _make_fact(
                fact_id="f_read",
                section="metrics",
                key_label=_loc(lang, "Sensor Telemetry Readings", "Leituras de Telemetria", "Lecturas de Telemetría", "Relevés Télémétriques", "Sensormesswerte"),
                value_surface=f"{read_str} (priority: {s_prio})",
                prose_variants=[
                    _loc(lang, f"Recorded integer sensor pressure readings in sequence were [{read_str}] under alert tier {s_prio}.",
                         f"As leituras inteiras de pressão em sequência foram [{read_str}] sob nível de alerta {s_prio}.",
                         f"Las lecturas enteras de presión en secuencia fueron [{read_str}] bajo nivel de alerta {s_prio}.",
                         f"Les relevés entiers de pression dans l'ordre sont [{read_str}] sous le niveau d'alerte {s_prio}.",
                         f"Die ganzzahligen Druckmesswerte in Reihenfolge lauteten [{read_str}] unter Alarmstufe {s_prio}."),
                ],
                evidence_anchor=read_str,
            ),
        ]

        i_seq = _pick_instr(rng, (
            "Return all visited checkpoint codes in exact source order, preserving repeated visits.",
            "Extract the ordered list of checkpoints traversed on the route, keeping duplicates.",
        ))
        i_nums = _pick_instr(rng, (
            "Extract the ordered list of integer sensor pressure readings.",
            "Return all recorded integer telemetry readings in source order.",
        ))
        i_cnt = _pick_instr(rng, (
            "Return the total number of checkpoint visits (including repeated visits) as an integer.",
            "Count how many total checkpoint entries appear in the inspection sequence.",
        ))
        i_rt = _pick_instr(rng, (
            "Extract the inspection route identifier.",
            "Copy the exact route ID from the checkpoint log.",
        ))
        i_pr = _pick_instr(rng, (
            "Select the alert priority enum level recorded for the telemetry readings.",
            "Return the priority classification for this telemetry log.",
        ))

        targets = [
            SlotTargetSpec(
                field_name="checkpoint_visit_sequence",
                field_type="list",
                field_spec=_spec_dict("checkpoint_visit_sequence", "list", i_seq, items="text", max_items=8, ordered=True),
                field_instructions=i_seq,
                semantic_skill="repeated_entities",
                semantic_skills=_skills("repeated_entities", lang, "ordered_unordered_list", "multi_span_list"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=seq,
                evidence_fact_ids=["f_seq"],
                evidence_anchors=[seq_str],
                counterfactual_key="checkpoint_visit_sequence",
            ),
            SlotTargetSpec(
                field_name="pressure_readings",
                field_type="list",
                field_spec=_spec_dict("pressure_readings", "list", i_nums, items="number", max_items=8, ordered=True),
                field_instructions=i_nums,
                semantic_skill="ordered_unordered_list",
                semantic_skills=_skills("ordered_unordered_list", lang, "multi_span_list"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=readings,
                evidence_fact_ids=["f_read"],
                evidence_anchors=[read_str],
                counterfactual_key="pressure_readings",
            ),
            SlotTargetSpec(
                field_name="total_checkpoint_visits",
                field_type="number",
                field_spec=_spec_dict("total_checkpoint_visits", "number", i_cnt, integer=True),
                field_instructions=i_cnt,
                semantic_skill="numeric_computation",
                semantic_skills=_skills("numeric_computation", lang, "repeated_entities"),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=len(seq),
                evidence_fact_ids=["f_seq"],
                evidence_anchors=[seq_str],
                counterfactual_key="total_checkpoint_visits",
            ),
            SlotTargetSpec(
                field_name="inspection_route_id",
                field_type="text",
                field_spec=_spec_dict("inspection_route_id", "text", i_rt),
                field_instructions=i_rt,
                semantic_skill="extractive_qa",
                semantic_skills=_skills("extractive_qa", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=route_id,
                evidence_fact_ids=["f_seq"],
                evidence_anchors=[route_id],
                counterfactual_key="inspection_route_id",
            ),
            SlotTargetSpec(
                field_name="telemetry_alert_priority",
                field_type="enum",
                field_spec=_spec_dict("telemetry_alert_priority", "enum", i_pr, enum=ENUM_SETS["priority"]),
                field_instructions=i_pr,
                semantic_skill="schema_guided_extraction",
                semantic_skills=_skills("schema_guided_extraction", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=prio,
                evidence_fact_ids=["f_read"],
                evidence_anchors=[s_prio],
                counterfactual_key="telemetry_alert_priority",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=route_id,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 10: Nested Object Relationships & Multi-Asset Dossier
# ---------------------------------------------------------------------------
class NestedObjectDossierScenario(BaseScenarioProgram):
    family_name = "nested_object_dossier"
    supported_types = ("object", "text", "date", "time", "number", "list")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        hubs = list(FICTIONAL_HUBS[lang])
        rng.shuffle(hubs)
        assets = []
        for idx in range(3):
            code = f"AST-{rng.randint(200, 999)}"
            d_chk = w.reference_date - dt.timedelta(days=rng.randint(2, 40))
            t_h = rng.randint(7, 19)
            t_m = rng.choice([0, 10, 25, 40, 55])
            verdict = rng.choice(ENUM_SETS["compliance_verdict"])
            cap = rng.choice([120, 250, 400, 650, 900])
            assets.append(
                {
                    "asset_code": code,
                    "facility": hubs[idx],
                    "inspection_date": d_chk,
                    "check_h": t_h,
                    "check_m": t_m,
                    "status": verdict,
                    "capacity": cap,
                    "optional_seal": None if (idx == 0 and rng.random() < 0.3) else f"SL-{rng.randint(100, 999)}",
                }
            )
        w.extra = {"assets": assets, "target_idx": rng.randint(0, 2)}
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        assets: list[dict[str, Any]] = world.extra["assets"]
        t_idx = int(world.extra["target_idx"]) % len(assets)
        tgt = assets[t_idx]

        facts: list[FactAtom] = []
        tgt_s_date = ""
        tgt_s_time = ""
        tgt_can_time = ""
        tgt_s_stat = ""
        for idx, a in enumerate(assets):
            s_d = format_date_locale(a["inspection_date"], lang, rng.randint(0, 4))
            s_t, can_t = format_time_locale(a["check_h"], a["check_m"], None, None, lang, rng.randint(0, 3))
            s_st = ENUM_LOCALIZED_SURFACE[a["status"]][lang]
            if idx == t_idx:
                tgt_s_date, tgt_s_time, tgt_can_time, tgt_s_stat = s_d, s_t, can_t, s_st
            seal_note = (
                f", seal {a['optional_seal']}" if a["optional_seal"] is not None else ""
            )
            facts.append(
                _make_fact(
                    fact_id=f"f_asset_{idx}",
                    section="items",
                    key_label=f"Asset {a['asset_code']}",
                    value_surface=f"{a['asset_code']} | {a['facility']} | {s_d} {s_t} | {s_st} | Cap: {a['capacity']}{seal_note}",
                    prose_variants=[
                        _loc(lang, f"Asset {a['asset_code']} stationed at {a['facility']} underwent check on {s_d} at {s_t} (capacity {a['capacity']} units, status: {s_st}{seal_note}).",
                             f"O ativo {a['asset_code']} alocado em {a['facility']} foi verificado em {s_d} às {s_t} (capacidade {a['capacity']} unidades, status: {s_st}{seal_note}).",
                             f"El activo {a['asset_code']} ubicado en {a['facility']} fue revisado el {s_d} a las {s_t} (capacidad {a['capacity']} unidades, estado: {s_st}{seal_note}).",
                             f"L'actif {a['asset_code']} situé à {a['facility']} a été contrôlé le {s_d} à {s_t} (capacité {a['capacity']} unités, statut : {s_st}{seal_note}).",
                             f"Anlage {a['asset_code']} am Standort {a['facility']} wurde am {s_d} um {s_t} geprüft (Kapazität {a['capacity']} Einheiten, Status: {s_st}{seal_note})."),
                    ],
                    evidence_anchor=a["asset_code"],
                    role="primary" if idx == t_idx else "distractor",
                )
            )

        i_obj = _pick_instr(rng, (
            f"Extract the nested dossier object specifically for asset {tgt['asset_code']} with keys asset_code, capacity, facility, inspection_date, and status.",
            f"Return the structured inspection record attached to {tgt['asset_code']}.",
        ))
        i_time = _pick_instr(rng, (
            f"Extract the 24-hour HH:MM check time specifically for asset {tgt['asset_code']}.",
            f"Return the inspection wall-clock time attached to {tgt['asset_code']}.",
        ))
        i_codes = _pick_instr(rng, (
            "Return the ordered list of all asset codes appearing in the dossier.",
            "Extract all asset_code identifiers in source order.",
        ))

        dossier_props = {
            "asset_code": _spec_dict("asset_code", "text", "Exact asset code.", nullable=False),
            "capacity": _spec_dict("capacity", "number", "Unit capacity integer.", nullable=False, integer=True),
            "facility": _spec_dict("facility", "text", "Facility location name.", nullable=False),
            "inspection_date": _spec_dict("inspection_date", "date", "Inspection ISO date YYYY-MM-DD.", nullable=False),
            "status": _spec_dict("status", "enum", "Compliance status enum.", nullable=False, enum=ENUM_SETS["compliance_verdict"]),
        }

        targets = [
            SlotTargetSpec(
                field_name="target_asset_record",
                field_type="object",
                field_spec=_spec_dict("target_asset_record", "object", i_obj, properties=dossier_props),
                field_instructions=i_obj,
                semantic_skill="nested_object_association",
                semantic_skills=_skills("nested_object_association", lang, "multi_entity_attribution"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value={
                    "asset_code": tgt["asset_code"],
                    "capacity": int(tgt["capacity"]),
                    "facility": tgt["facility"],
                    "inspection_date": tgt["inspection_date"].isoformat(),
                    "status": tgt["status"],
                },
                evidence_fact_ids=[f"f_asset_{t_idx}"],
                evidence_anchors=[tgt["asset_code"], tgt["facility"], tgt_s_date, tgt_s_stat],
                counterfactual_key="target_asset_record",
            ),
            SlotTargetSpec(
                field_name="target_asset_check_time",
                field_type="time",
                field_spec=_spec_dict("target_asset_check_time", "time", i_time),
                field_instructions=i_time,
                semantic_skill="multi_entity_attribution",
                semantic_skills=_skills("multi_entity_attribution", lang, "temporal_relation"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=tgt_can_time,
                evidence_fact_ids=[f"f_asset_{t_idx}"],
                evidence_anchors=[tgt_s_time],
                counterfactual_key="target_asset_check_time",
            ),
            SlotTargetSpec(
                field_name="dossier_asset_codes",
                field_type="list",
                field_spec=_spec_dict("dossier_asset_codes", "list", i_codes, items="text", max_items=6, ordered=True),
                field_instructions=i_codes,
                semantic_skill="ordered_unordered_list",
                semantic_skills=_skills("ordered_unordered_list", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=[a["asset_code"] for a in assets],
                evidence_fact_ids=[f"f_asset_{i}" for i in range(len(assets))],
                evidence_anchors=[a["asset_code"] for a in assets],
                counterfactual_key="dossier_asset_codes",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=tgt["asset_code"],
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 11: Closed-Vocabulary Enum Classification with Negated Decoys
# ---------------------------------------------------------------------------
class EnumPolicyClassificationScenario(BaseScenarioProgram):
    family_name = "enum_policy_classification"
    supported_types = ("enum", "boolean", "text", "date")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        decoy_verdict, active_verdict = rng.sample(ENUM_SETS["compliance_verdict"], k=2)
        decoy_prio, active_prio = rng.sample(ENUM_SETS["priority"], k=2)
        eff_date = w.reference_date + dt.timedelta(days=rng.randint(1, 14))
        escalated = active_prio in ("high", "critical")
        w.enum_states = {
            "decoy_verdict": decoy_verdict,
            "active_verdict": active_verdict,
            "decoy_prio": decoy_prio,
            "active_prio": active_prio,
        }
        w.extra = {"effective_date": eff_date, "escalated": escalated, "policy_code": f"POL-{rng.randint(100, 999)}"}
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        es = world.enum_states
        s_dv = ENUM_LOCALIZED_SURFACE[es["decoy_verdict"]][lang]
        s_av = ENUM_LOCALIZED_SURFACE[es["active_verdict"]][lang]
        s_dp = ENUM_LOCALIZED_SURFACE[es["decoy_prio"]][lang]
        s_ap = ENUM_LOCALIZED_SURFACE[es["active_prio"]][lang]
        s_ed = format_date_locale(world.extra["effective_date"], lang, rng.randint(0, 4))
        pol = str(world.extra["policy_code"])
        esc = bool(world.extra["escalated"])
        esc_phrase = (
            _loc(lang, "executive escalation is triggered", "escalonamento executivo acionado",
                 "escalamiento ejecutivo activado", "escalade exécutive déclenchée", "Management-Eskalation ausgelöst")
            if esc
            else _loc(lang, "no executive escalation is required", "nenhum escalonamento executivo é exigido",
                      "no se requiere escalamiento ejecutivo", "aucune escalade exécutive n'est requise", "keine Management-Eskalation erforderlich")
        )

        facts = [
            _make_fact(
                fact_id="f_verdict",
                section="clauses",
                key_label=_loc(lang, "Compliance Classification", "Classificação de Conformidade", "Clasificación de Cumplimiento", "Classification de Conformité", "Konformitätseinstufung"),
                value_surface=f"{pol}: {s_av} (effective {s_ed}; rejected draft: {s_dv})",
                prose_variants=[
                    _loc(lang, f"Under policy {pol}, the preliminary rating of {s_dv} was overturned; the final binding compliance verdict is {s_av}, effective {s_ed}.",
                         f"Pela política {pol}, a classificação preliminar {s_dv} foi descartada; o veredito final vigente é {s_av}, a partir de {s_ed}.",
                         f"Bajo la política {pol}, la calificación preliminar de {s_dv} fue anulada; el dictamen final vigente es {s_av}, efectivo el {s_ed}.",
                         f"Selon la politique {pol}, l'avis préliminaire {s_dv} a été annulé ; le verdict final en vigueur est {s_av}, applicable le {s_ed}.",
                         f"Gemäß Richtlinie {pol} wurde die vorläufige Einstufung {s_dv} aufgehoben; das verbindliche Endergebnis lautet {s_av}, wirksam ab {s_ed}."),
                ],
                evidence_anchor=s_av,
            ),
            _make_fact(
                fact_id="f_prio",
                section="clauses",
                key_label=_loc(lang, "Handling Priority", "Prioridade de Tratamento", "Prioridad de Atención", "Priorité de Traitement", "Bearbeitungspriorität"),
                value_surface=f"{s_ap} — {esc_phrase}",
                prose_variants=[
                    _loc(lang, f"Queue priority is set to {s_ap} (not {s_dp}); consequently, {esc_phrase}.",
                         f"A prioridade da fila foi definida como {s_ap} (não {s_dp}); portanto, {esc_phrase}.",
                         f"La prioridad de cola se fijó en {s_ap} (no {s_dp}); por consiguiente, {esc_phrase}.",
                         f"La priorité de traitement est fixée à {s_ap} (et non {s_dp}) ; par conséquent, {esc_phrase}.",
                         f"Die Bearbeitungspriorität lautet {s_ap} (nicht {s_dp}); demnach gilt: {esc_phrase}."),
                ],
                evidence_anchor=s_ap,
            ),
        ]

        i_v = _pick_instr(rng, (
            "Select the final binding compliance verdict enum value (ignoring the overturned preliminary rating).",
            "Return the active compliance_verdict classification.",
        ))
        i_p = _pick_instr(rng, (
            "Select the active queue handling priority enum value (ignoring the negated priority).",
            "Return the final priority tier for this policy determination.",
        ))
        i_b = _pick_instr(rng, (
            "Return true if executive escalation is triggered, or false if no executive escalation is required.",
            "Is executive escalation required under this ruling?",
        ))
        i_pol = _pick_instr(rng, (
            "Extract the policy identifier code.",
            "Copy the exact policy code referenced in the compliance classification.",
        ))

        targets = [
            SlotTargetSpec(
                field_name="final_compliance_verdict",
                field_type="enum",
                field_spec=_spec_dict("final_compliance_verdict", "enum", i_v, enum=ENUM_SETS["compliance_verdict"]),
                field_instructions=i_v,
                semantic_skill="superseded_value",
                semantic_skills=_skills("superseded_value", lang, "legal_entailment"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=es["active_verdict"],
                evidence_fact_ids=["f_verdict"],
                evidence_anchors=[s_av],
                counterfactual_key="final_compliance_verdict",
            ),
            SlotTargetSpec(
                field_name="active_handling_priority",
                field_type="enum",
                field_spec=_spec_dict("active_handling_priority", "enum", i_p, enum=ENUM_SETS["priority"]),
                field_instructions=i_p,
                semantic_skill="boolean_negation",
                semantic_skills=_skills("boolean_negation", lang, "schema_guided_extraction"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=es["active_prio"],
                evidence_fact_ids=["f_prio"],
                evidence_anchors=[s_ap],
                counterfactual_key="active_handling_priority",
            ),
            SlotTargetSpec(
                field_name="executive_escalation_required",
                field_type="boolean",
                field_spec=_spec_dict("executive_escalation_required", "boolean", i_b),
                field_instructions=i_b,
                semantic_skill="boolean_negation",
                semantic_skills=_skills("boolean_negation", lang, "boolean_entailment"),
                difficulty="medium",
                observability_state="present" if esc else "false",
                expected_status="present",
                expected_value=esc,
                evidence_fact_ids=["f_prio"],
                evidence_anchors=[esc_phrase],
                counterfactual_key="executive_escalation_required",
            ),
            SlotTargetSpec(
                field_name="policy_code",
                field_type="text",
                field_spec=_spec_dict("policy_code", "text", i_pol),
                field_instructions=i_pol,
                semantic_skill="extractive_qa",
                semantic_skills=_skills("extractive_qa", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=pol,
                evidence_fact_ids=["f_verdict"],
                evidence_anchors=[pol],
                counterfactual_key="policy_code",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=pol,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 12: Rich ISO 8601 & Numeric Durations + Derived Timestamp Intervals
# ---------------------------------------------------------------------------
class DurationSlaIntervalsScenario(BaseScenarioProgram):
    family_name = "duration_sla_intervals"
    supported_types = ("duration", "time", "date", "number")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        # Strict ISO duration shape variety: weeks, months/years, days, compound H+M, exact zero PT0S
        iso_mode = rng.choice(["weeks", "ym", "hm", "days", "zero"])
        if iso_mode == "weeks":
            comp = {"weeks": rng.choice([2, 3, 4, 6, 8])}
        elif iso_mode == "ym":
            comp = {"years": rng.choice([1, 2, 3]), "months": rng.choice([0, 3, 6])}
        elif iso_mode == "hm":
            comp = {"hours": rng.choice([1, 2, 3, 5]), "minutes": rng.choice([15, 30, 45])}
        elif iso_mode == "days":
            comp = {"days": rng.choice([5, 10, 14, 21, 30, 45, 90])}
        else:
            comp = {}

        # Derived elapsed duration between two same-day timestamps
        t1_h = rng.randint(8, 13)
        t1_m = rng.choice([0, 15, 30, 45])
        elap_m = rng.choice([45, 75, 90, 135, 150, 180])
        tot2 = t1_h * 60 + t1_m + elap_m
        t2_h, t2_m = tot2 // 60, tot2 % 60
        num_hours = round(elap_m / 60.0, 2)
        # Competing decoy SLA
        decoy_days = rng.choice([7, 15, 60])
        w.extra = {
            "iso_comp": comp,
            "t1_h": t1_h, "t1_m": t1_m,
            "t2_h": t2_h, "t2_m": t2_m,
            "elap_m": elap_m, "num_hours": num_hours,
            "decoy_days": decoy_days,
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        ex = world.extra
        s_iso, canon_iso = format_duration_locale(lang=lang, style=rng.randint(0, 3), **ex["iso_comp"])
        s_decoy, _ = format_duration_locale(days=ex["decoy_days"], lang=lang, style=rng.randint(0, 2))
        s_t1, can_t1 = format_time_locale(ex["t1_h"], ex["t1_m"], None, None, lang, rng.randint(0, 3))
        s_t2, can_t2 = format_time_locale(ex["t2_h"], ex["t2_m"], None, None, lang, rng.randint(0, 3))
        elap_h, elap_rem = divmod(int(ex["elap_m"]), 60)
        _, derived_iso = format_duration_locale(hours=elap_h, minutes=elap_rem, lang=lang, style=0)

        facts = [
            _make_fact(
                fact_id="f_iso",
                section="metrics",
                key_label=_loc(lang, "Active Retention Window", "Prazo de Retenção Ativo", "Plazo de Retención Activo", "Durée de Conservation Active", "Aktive Aufbewahrungsfrist"),
                value_surface=f"{s_iso} (legacy tier: {s_decoy})",
                prose_variants=[
                    _loc(lang, f"Active enterprise retention duration is {s_iso} (replacing the retired legacy tier of {s_decoy}).",
                         f"A duração ativa de retenção corporativa é de {s_iso} (substituindo o antigo plano de {s_decoy}).",
                         f"La duración activa de retención empresarial es de {s_iso} (en reemplazo del nivel anterior de {s_decoy}).",
                         f"La durée active de conservation est de {s_iso} (remplaçant l'ancien palier de {s_decoy}).",
                         f"Die aktive Aufbewahrungsdauer beträgt {s_iso} (ersetzt die alte Stufe von {s_decoy})."),
                ],
                evidence_anchor=s_iso,
            ),
            _make_fact(
                fact_id="f_run",
                section="timeline",
                key_label=_loc(lang, "Batch Execution Interval", "Intervalo de Execução", "Intervalo de Ejecución", "Intervalle d'Exécution", "Ausführungsintervall"),
                value_surface=f"{s_t1} -> {s_t2}",
                prose_variants=[
                    _loc(lang, f"Automated recovery batch started at {s_t1} and finished on the same day at {s_t2}.",
                         f"O lote automático de recuperação iniciou às {s_t1} e encerrou no mesmo dia às {s_t2}.",
                         f"El proceso automático de recuperación comenzó a las {s_t1} y terminó el mismo día a las {s_t2}.",
                         f"Le lot de récupération automatique a démarré à {s_t1} et s'est achevé le même jour à {s_t2}.",
                         f"Der automatische Wiederherstellungslauf startete um {s_t1} und endete am selben Tag um {s_t2}."),
                ],
                evidence_anchor=s_t1,
            ),
        ]

        i_ret = _pick_instr(rng, (
            "Extract the active enterprise retention duration as a strict ISO 8601 duration string (use PT0S for explicit zero).",
            "Return the binding retention period in strict ISO 8601 duration format.",
        ))
        i_der_iso = _pick_instr(rng, (
            "Compute the elapsed duration between the recovery batch start and finish times as a strict ISO 8601 duration.",
            "Return the elapsed execution time from start to finish in ISO 8601 duration format.",
        ))
        i_der_hrs = _pick_instr(rng, (
            "Compute the elapsed recovery batch execution duration in decimal hours.",
            "Return the batch execution duration as a numeric value in hours.",
        ))
        i_t1 = _pick_instr(rng, (
            "Extract the automated recovery batch start time in 24-hour HH:MM format.",
            "Return the batch start timestamp in 24-hour HH:MM.",
        ))

        targets = [
            SlotTargetSpec(
                field_name="active_retention_duration",
                field_type="duration",
                field_spec=_spec_dict(
                    "active_retention_duration", "duration", i_ret,
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions=i_ret,
                semantic_skill="superseded_value",
                semantic_skills=_skills("superseded_value", lang, "relative_date_interval", "locale_formatting"),
                difficulty="hard",
                observability_state="zero" if canon_iso == "PT0S" else "present",
                expected_status="present",
                expected_value=canon_iso,
                evidence_fact_ids=["f_iso"],
                evidence_anchors=[s_iso],
                counterfactual_key="active_retention_duration",
            ),
            SlotTargetSpec(
                field_name="batch_elapsed_iso_duration",
                field_type="duration",
                field_spec=_spec_dict(
                    "batch_elapsed_iso_duration", "duration", i_der_iso,
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions=i_der_iso,
                semantic_skill="relative_date_interval",
                semantic_skills=_skills("relative_date_interval", lang, "temporal_relation"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=derived_iso,
                evidence_fact_ids=["f_run"],
                evidence_anchors=[s_t1, s_t2],
                counterfactual_key="batch_elapsed_iso_duration",
            ),
            SlotTargetSpec(
                field_name="batch_elapsed_hours",
                field_type="duration",
                field_spec=_spec_dict(
                    "batch_elapsed_hours", "duration", i_der_hrs, unit="hours", decimals=2,
                    constraints={"duration_contract": {"representation": "numeric", "unit": "hours"}},
                ),
                field_instructions=i_der_hrs,
                semantic_skill="unit_quantity_conversion",
                semantic_skills=_skills("unit_quantity_conversion", lang, "numeric_computation"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=float(ex["num_hours"]),
                evidence_fact_ids=["f_run"],
                evidence_anchors=[s_t1, s_t2],
                counterfactual_key="batch_elapsed_hours",
            ),
            SlotTargetSpec(
                field_name="batch_start_time",
                field_type="time",
                field_spec=_spec_dict("batch_start_time", "time", i_t1),
                field_instructions=i_t1,
                semantic_skill="temporal_relation",
                semantic_skills=_skills("temporal_relation", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=can_t1,
                evidence_fact_ids=["f_run"],
                evidence_anchors=[s_t1],
                counterfactual_key="batch_start_time",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=can_t1,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 13: Multi-Leg Travel & Booking Confirmation
# ---------------------------------------------------------------------------
class TravelBookingItineraryScenario(BaseScenarioProgram):
    family_name = "travel_booking_itinerary"
    supported_types = ("time", "duration", "date", "object", "enum", "number", "boolean")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        hubs = list(FICTIONAL_HUBS[lang])
        rng.shuffle(hubs)
        d1 = w.reference_date + dt.timedelta(days=rng.randint(3, 18))
        d2 = d1 + dt.timedelta(days=rng.randint(1, 5))
        dep_h, dep_m = rng.randint(6, 17), rng.choice([0, 10, 25, 40, 50])
        dur_h, dur_m = rng.choice([1, 2, 3, 4]), rng.choice([15, 30, 45])
        arr_tot = dep_h * 60 + dep_m + dur_h * 60 + dur_m
        arr_h, arr_m = (arr_tot // 60) % 24, arr_tot % 60
        tz = rng.choice([None, "+01:00", "-04:00", "+00:00"])
        _, iso_dur = format_duration_locale(hours=dur_h, minutes=dur_m, lang=lang, style=0)
        bags = rng.choice([0, 1, 2])
        b1_status = rng.choice(["confirmed", "rescheduled"])
        b2_status = "cancelled"

        w.bookings = [
            BookingRecord(
                booking_ref=f"BK-{rng.randint(10000, 99999)}",
                traveler_id=w.people[0].entity_id,
                origin=hubs[0],
                destination=hubs[1],
                depart_date=d1,
                depart_time=f"{dep_h:02d}:{dep_m:02d}",
                arrive_time=f"{arr_h:02d}:{arr_m:02d}",
                tz_offset=tz,
                duration_iso=iso_dur,
                fare=round(rng.uniform(210.0, 980.0), 2),
                currency=w.currency,
                baggage_count=bags,
                status=b1_status,
                seat_or_room=f"{rng.randint(4, 29)}{rng.choice(['A', 'C', 'D', 'F'])}",
            ),
            BookingRecord(
                booking_ref=f"BK-{rng.randint(10000, 99999)}",
                traveler_id=w.people[1].entity_id,
                origin=hubs[2],
                destination=hubs[3],
                depart_date=d2,
                depart_time="19:15",
                arrive_time="21:00",
                tz_offset=None,
                duration_iso="PT1H45M",
                fare=round(rng.uniform(180.0, 620.0), 2),
                currency=w.currency,
                baggage_count=1,
                status=b2_status,
                seat_or_room="14B",
            ),
        ]
        w.extra = {"dep_h": dep_h, "dep_m": dep_m, "dur_h": dur_h, "dur_m": dur_m}
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        b1, b2 = world.bookings[:2]
        traveler = world.people[0]
        other_t = world.people[1]
        ex = world.extra
        s_d1 = format_date_locale(b1.depart_date, lang, rng.randint(0, 4))
        s_d2 = format_date_locale(b2.depart_date, lang, rng.randint(0, 4))
        s_dep, can_dep = format_time_locale(ex["dep_h"], ex["dep_m"], None, b1.tz_offset, lang, rng.randint(0, 3))
        s_dur, iso_dur = format_duration_locale(hours=ex["dur_h"], minutes=ex["dur_m"], lang=lang, style=rng.randint(0, 3))
        s_fare1 = format_currency_locale(b1.fare, b1.currency, lang, rng.randint(0, 2))
        s_fare2 = format_currency_locale(b2.fare, b2.currency, lang, rng.randint(0, 2))
        s_st1 = ENUM_LOCALIZED_SURFACE[b1.status][lang]
        s_st2 = ENUM_LOCALIZED_SURFACE[b2.status][lang]

        facts = [
            _make_fact(
                fact_id="f_b1",
                section="timeline",
                key_label=f"Booking {b1.booking_ref}",
                value_surface=f"{b1.booking_ref} | {traveler.full_name} | {b1.origin} -> {b1.destination} | {s_d1} {s_dep} ({s_dur}) | {s_fare1} | Bags: {b1.baggage_count} | {s_st1}",
                prose_variants=[
                    _loc(lang, f"Reservation {b1.booking_ref} for {traveler.full_name} ({s_st1}): departs {b1.origin} for {b1.destination} on {s_d1} at {s_dep}, travel duration {s_dur}, fare {s_fare1}, checked bags: {b1.baggage_count}.",
                         f"Reserva {b1.booking_ref} para {traveler.full_name} ({s_st1}): parte de {b1.origin} para {b1.destination} em {s_d1} às {s_dep}, duração {s_dur}, tarifa {s_fare1}, bagagens despachadas: {b1.baggage_count}.",
                         f"Reserva {b1.booking_ref} para {traveler.full_name} ({s_st1}): sale de {b1.origin} hacia {b1.destination} el {s_d1} a las {s_dep}, duración {s_dur}, tarifa {s_fare1}, equipajes facturados: {b1.baggage_count}.",
                         f"Réservation {b1.booking_ref} pour {traveler.full_name} ({s_st1}) : départ de {b1.origin} vers {b1.destination} le {s_d1} à {s_dep}, durée {s_dur}, tarif {s_fare1}, bagages en soute : {b1.baggage_count}.",
                         f"Buchung {b1.booking_ref} für {traveler.full_name} ({s_st1}): Abreise ab {b1.origin} nach {b1.destination} am {s_d1} um {s_dep}, Reisedauer {s_dur}, Tarif {s_fare1}, Aufgabegepäck: {b1.baggage_count}."),
                ],
                evidence_anchor=b1.booking_ref,
            ),
            _make_fact(
                fact_id="f_b2",
                section="timeline",
                key_label=f"Booking {b2.booking_ref}",
                value_surface=f"{b2.booking_ref} | {other_t.full_name} | {b2.origin} -> {b2.destination} | {s_d2} {b2.depart_time} | {s_fare2} | {s_st2}",
                prose_variants=[
                    _loc(lang, f"Separate itinerary {b2.booking_ref} for {other_t.full_name} ({b2.origin} to {b2.destination} on {s_d2} at {b2.depart_time}, fare {s_fare2}) is currently {s_st2}.",
                         f"O itinerário separado {b2.booking_ref} de {other_t.full_name} ({b2.origin} para {b2.destination} em {s_d2} às {b2.depart_time}, tarifa {s_fare2}) encontra-se {s_st2}.",
                         f"El itinerario separado {b2.booking_ref} de {other_t.full_name} ({b2.origin} a {b2.destination} el {s_d2} a las {b2.depart_time}, tarifa {s_fare2}) figura como {s_st2}.",
                         f"L'itinéraire distinct {b2.booking_ref} de {other_t.full_name} ({b2.origin} vers {b2.destination} le {s_d2} à {b2.depart_time}, tarif {s_fare2}) est actuellement {s_st2}.",
                         f"Die separate Buchung {b2.booking_ref} für {other_t.full_name} ({b2.origin} nach {b2.destination} am {s_d2} um {b2.depart_time}, Tarif {s_fare2}) ist derzeit {s_st2}."),
                ],
                evidence_anchor=b2.booking_ref,
                role="distractor",
            ),
        ]

        i_obj = _pick_instr(rng, (
            f"Extract the booking summary object for reservation {b1.booking_ref} with keys booking_ref, depart_date, destination, origin, and status.",
            f"Return the structured trip leg object attached to {b1.booking_ref}.",
        ))
        i_dep = _pick_instr(rng, (
            f"Extract the departure time for reservation {b1.booking_ref} in 24-hour format (including any UTC offset).",
            f"Return the 24-hour departure timestamp for {b1.booking_ref}.",
        ))
        i_dur = _pick_instr(rng, (
            f"Extract the travel duration for reservation {b1.booking_ref} as an ISO 8601 duration.",
            f"Return the transit duration of {b1.booking_ref} in ISO 8601 format.",
        ))
        i_bags = _pick_instr(rng, (
            f"Extract the number of checked bags included on reservation {b1.booking_ref} (zero is a valid integer).",
            f"Return the checked baggage count for {b1.booking_ref}.",
        ))
        i_b2_active = _pick_instr(rng, (
            f"Return true if reservation {b2.booking_ref} is active/confirmed, or false if it is cancelled.",
            f"Is booking {b2.booking_ref} currently active?",
        ))

        leg_props = {
            "booking_ref": _spec_dict("booking_ref", "text", "Booking reference code.", nullable=False),
            "depart_date": _spec_dict("depart_date", "date", "Departure ISO date YYYY-MM-DD.", nullable=False),
            "destination": _spec_dict("destination", "text", "Destination hub name.", nullable=False),
            "origin": _spec_dict("origin", "text", "Origin hub name.", nullable=False),
            "status": _spec_dict("status", "enum", "Booking status enum.", nullable=False, enum=ENUM_SETS["booking_status"]),
        }

        targets = [
            SlotTargetSpec(
                field_name="primary_booking_leg",
                field_type="object",
                field_spec=_spec_dict("primary_booking_leg", "object", i_obj, properties=leg_props),
                field_instructions=i_obj,
                semantic_skill="nested_object_association",
                semantic_skills=_skills("nested_object_association", lang, "multi_entity_attribution"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value={
                    "booking_ref": b1.booking_ref,
                    "depart_date": b1.depart_date.isoformat(),
                    "destination": b1.destination,
                    "origin": b1.origin,
                    "status": b1.status,
                },
                evidence_fact_ids=["f_b1"],
                evidence_anchors=[b1.booking_ref, b1.origin, b1.destination, s_d1, s_st1],
                counterfactual_key="primary_booking_leg",
            ),
            SlotTargetSpec(
                field_name="primary_departure_time",
                field_type="time",
                field_spec=_spec_dict("primary_departure_time", "time", i_dep),
                field_instructions=i_dep,
                semantic_skill="temporal_relation",
                semantic_skills=_skills("temporal_relation", lang, "multi_entity_attribution"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value=can_dep,
                evidence_fact_ids=["f_b1"],
                evidence_anchors=[s_dep],
                counterfactual_key="primary_departure_time",
            ),
            SlotTargetSpec(
                field_name="primary_travel_duration",
                field_type="duration",
                field_spec=_spec_dict(
                    "primary_travel_duration", "duration", i_dur,
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions=i_dur,
                semantic_skill="relative_date_interval",
                semantic_skills=_skills("relative_date_interval", lang),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=iso_dur,
                evidence_fact_ids=["f_b1"],
                evidence_anchors=[s_dur],
                counterfactual_key="primary_travel_duration",
            ),
            SlotTargetSpec(
                field_name="checked_baggage_count",
                field_type="number",
                field_spec=_spec_dict("checked_baggage_count", "number", i_bags, integer=True),
                field_instructions=i_bags,
                semantic_skill="competing_numbers",
                semantic_skills=_skills("competing_numbers", lang, "multi_entity_attribution"),
                difficulty="medium",
                observability_state="zero" if b1.baggage_count == 0 else "present",
                expected_status="present",
                expected_value=b1.baggage_count,
                evidence_fact_ids=["f_b1"],
                evidence_anchors=[str(b1.baggage_count)],
                counterfactual_key="checked_baggage_count",
            ),
            SlotTargetSpec(
                field_name="secondary_booking_active",
                field_type="boolean",
                field_spec=_spec_dict("secondary_booking_active", "boolean", i_b2_active),
                field_instructions=i_b2_active,
                semantic_skill="boolean_negation",
                semantic_skills=_skills("boolean_negation", lang, "multi_entity_attribution"),
                difficulty="medium",
                observability_state="false" if b2.status == "cancelled" else "present",
                expected_status="present",
                expected_value=(b2.status != "cancelled"),
                evidence_fact_ids=["f_b2"],
                evidence_anchors=[s_st2],
                counterfactual_key="secondary_booking_active",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=b1.booking_ref,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# ---------------------------------------------------------------------------
# Scenario 14: Strictly Fictional Clinical / Safety Triage Record
# ---------------------------------------------------------------------------
class MedicalIncidentTriageScenario(BaseScenarioProgram):
    family_name = "medical_incident_triage"
    supported_types = ("text", "enum", "boolean", "duration", "time", "date", "list", "object")

    def build_world(self, rng: random.Random, lang: str, seed: int) -> WorldState:
        w = _base_world(rng, lang, self.family_name, seed)
        patient_code = f"PT-{rng.randint(10000, 99999)}"
        triage = rng.choice(ENUM_SETS["triage_level"])
        allergies_present = rng.random() < 0.45
        followup_days = rng.choice([3, 7, 14, 21, 30])
        followup_date = w.reference_date + dt.timedelta(days=followup_days)
        obs_h = rng.randint(7, 21)
        obs_m = rng.choice([5, 15, 30, 45])
        dosage_hrs = rng.choice([6, 8, 12, 24])
        panels = rng.sample(["CBC-01", "CMP-04", "ECG-02", "BMP-07", "LIP-03", "OXI-09"], k=rng.randint(2, 4))
        w.ordered_tags = panels
        w.extra = {
            "patient_code": patient_code,
            "triage": triage,
            "allergies_present": allergies_present,
            "followup_days": followup_days,
            "followup_date": followup_date,
            "obs_h": obs_h, "obs_m": obs_m,
            "dosage_hrs": dosage_hrs,
        }
        return w

    def compile_bundle(self, world: WorldState, rng: random.Random) -> ScenarioBundle:
        lang = world.language
        ex = world.extra
        pt_code = str(ex["patient_code"])
        clinician = world.people[0]
        triage = str(ex["triage"])
        s_triage = ENUM_LOCALIZED_SURFACE[triage][lang]
        s_fdate = format_date_locale(ex["followup_date"], lang, rng.randint(0, 4))
        s_obst, can_obst = format_time_locale(ex["obs_h"], ex["obs_m"], None, None, lang, rng.randint(0, 3))
        s_dose, iso_dose = format_duration_locale(hours=ex["dosage_hrs"], lang=lang, style=rng.randint(0, 3))
        allergy_flag = bool(ex["allergies_present"])
        allergy_text = (
            _loc(lang, "confirmed latex sensitivity reported (allergy present)", "sensibilidade confirmada ao látex (alergia presente)",
                 "sensibilidad confirmada al látex (alergia presente)", "sensibilité confirmée au latex (allergie présente)",
                 "bestätigte Latexempfindlichkeit (Allergie vorhanden)")
            if allergy_flag
            else _loc(lang, "no known drug or material allergies (explicitly denied)", "sem alergias conhecidas (explicitamente negadas)",
                      "sin alergias conocidas (explícitamente negadas)", "aucune allergie connue (explicitement niée)",
                      "keine bekannten Allergien (ausdrücklich verneint)")
        )
        panels_str = ", ".join(world.ordered_tags)

        facts = [
            _make_fact(
                fact_id="f_triage",
                section="header",
                key_label=_loc(lang, "Synthetic Case Summary", "Resumo do Caso Fictício", "Resumen del Caso Ficticio", "Résumé du Cas Fictif", "Fiktive Fallzusammenfassung"),
                value_surface=f"{pt_code} | {s_triage} | {s_obst} | {clinician.full_name}",
                prose_variants=[
                    _loc(lang, f"Fictional case {pt_code} was triaged at {s_obst} by {clinician.full_name} under acuity tier {s_triage}.",
                         f"O caso fictício {pt_code} foi triado às {s_obst} por {clinician.full_name} com nível {s_triage}.",
                         f"El caso ficticio {pt_code} fue clasificado a las {s_obst} por {clinician.full_name} en nivel {s_triage}.",
                         f"Le dossier fictif {pt_code} a été évalué à {s_obst} par {clinician.full_name} au niveau {s_triage}.",
                         f"Der fiktive Fall {pt_code} wurde um {s_obst} von {clinician.full_name} in Stufe {s_triage} eingestuft."),
                ],
                evidence_anchor=pt_code,
            ),
            _make_fact(
                fact_id="f_allergy",
                section="clauses",
                key_label=_loc(lang, "Allergy Screening", "Triagem de Alergias", "Detección de Alergias", "Dépistage des Allergies", "Allergieprüfung"),
                value_surface=allergy_text,
                prose_variants=[
                    _loc(lang, f"Synthetic intake screening for {pt_code}: {allergy_text}.",
                         f"Triagem fictícia de admissão para {pt_code}: {allergy_text}.",
                         f"Evaluación ficticia de ingreso para {pt_code}: {allergy_text}.",
                         f"Bilan d'admission fictif pour {pt_code} : {allergy_text}.",
                         f"Fiktive Aufnahmekontrolle für {pt_code}: {allergy_text}."),
                ],
                evidence_anchor=allergy_text,
            ),
            _make_fact(
                fact_id="f_plan",
                section="timeline",
                key_label=_loc(lang, "Monitoring & Follow-up", "Monitoramento e Retorno", "Seguimiento y Control", "Suivi et Protocole", "Nachsorgeplan"),
                value_surface=f"Interval: {s_dose} | Follow-up: {s_fdate} | Panels: {panels_str}",
                prose_variants=[
                    _loc(lang, f"Synthetic protocol specifies monitoring interval of {s_dose}, diagnostic panels [{panels_str}], and follow-up review on {s_fdate}.",
                         f"O protocolo fictício define intervalo de monitoramento de {s_dose}, painéis diagnósticos [{panels_str}] e retorno em {s_fdate}.",
                         f"El protocolo ficticio indica intervalo de control de {s_dose}, paneles diagnósticos [{panels_str}] y cita de seguimiento el {s_fdate}.",
                         f"Le protocole fictif prévoit un intervalle de suivi de {s_dose}, les bilans [{panels_str}] et une visite le {s_fdate}.",
                         f"Das fiktive Protokoll sieht ein Überwachungsintervall von {s_dose}, die Tests [{panels_str}] und eine Nachkontrolle am {s_fdate} vor."),
                ],
                evidence_anchor=s_dose,
            ),
        ]

        i_obj = _pick_instr(rng, (
            "Extract the synthetic intake object with keys followup_date, patient_code, triage_level, and triage_time.",
            "Return the structured clinical triage summary object for this fictional case.",
        ))
        i_alg = _pick_instr(rng, (
            "Return true if any allergy was reported, or false if allergies were explicitly denied/absent.",
            "Does this synthetic record report a known allergy?",
        ))
        i_dur = _pick_instr(rng, (
            "Extract the monitoring interval as a strict ISO 8601 duration.",
            "Return the scheduled monitoring interval in ISO 8601 duration format.",
        ))
        i_pan = _pick_instr(rng, (
            "Return the ordered list of diagnostic panel codes recorded in the protocol.",
            "Extract all diagnostic panel codes in source order.",
        ))

        med_props = {
            "followup_date": _spec_dict("followup_date", "date", "Follow-up ISO date YYYY-MM-DD.", nullable=False),
            "patient_code": _spec_dict("patient_code", "text", "Synthetic patient code.", nullable=False),
            "triage_level": _spec_dict("triage_level", "enum", "Triage acuity enum.", nullable=False, enum=ENUM_SETS["triage_level"]),
            "triage_time": _spec_dict("triage_time", "time", "24-hour HH:MM triage timestamp.", nullable=False),
        }

        targets = [
            SlotTargetSpec(
                field_name="triage_case_summary",
                field_type="object",
                field_spec=_spec_dict("triage_case_summary", "object", i_obj, properties=med_props),
                field_instructions=i_obj,
                semantic_skill="nested_object_association",
                semantic_skills=_skills("nested_object_association", lang, "schema_guided_extraction"),
                difficulty="hard",
                observability_state="present",
                expected_status="present",
                expected_value={
                    "followup_date": ex["followup_date"].isoformat(),
                    "patient_code": pt_code,
                    "triage_level": triage,
                    "triage_time": can_obst,
                },
                evidence_fact_ids=["f_triage", "f_plan"],
                evidence_anchors=[pt_code, s_triage, s_obst, s_fdate],
                counterfactual_key="triage_case_summary",
            ),
            SlotTargetSpec(
                field_name="allergy_reported",
                field_type="boolean",
                field_spec=_spec_dict("allergy_reported", "boolean", i_alg),
                field_instructions=i_alg,
                semantic_skill="boolean_negation",
                semantic_skills=_skills("boolean_negation", lang, "boolean_entailment"),
                difficulty="medium",
                observability_state="present" if allergy_flag else "false",
                expected_status="present",
                expected_value=allergy_flag,
                evidence_fact_ids=["f_allergy"],
                evidence_anchors=[allergy_text],
                counterfactual_key="allergy_reported",
            ),
            SlotTargetSpec(
                field_name="monitoring_interval",
                field_type="duration",
                field_spec=_spec_dict(
                    "monitoring_interval", "duration", i_dur,
                    constraints={"duration_contract": {"representation": "iso8601"}},
                ),
                field_instructions=i_dur,
                semantic_skill="relative_date_interval",
                semantic_skills=_skills("relative_date_interval", lang),
                difficulty="medium",
                observability_state="present",
                expected_status="present",
                expected_value=iso_dose,
                evidence_fact_ids=["f_plan"],
                evidence_anchors=[s_dose],
                counterfactual_key="monitoring_interval",
            ),
            SlotTargetSpec(
                field_name="diagnostic_panel_codes",
                field_type="list",
                field_spec=_spec_dict("diagnostic_panel_codes", "list", i_pan, items="text", max_items=6, ordered=True),
                field_instructions=i_pan,
                semantic_skill="ordered_unordered_list",
                semantic_skills=_skills("ordered_unordered_list", lang),
                difficulty="easy",
                observability_state="present",
                expected_status="present",
                expected_value=list(world.ordered_tags),
                evidence_fact_ids=["f_plan"],
                evidence_anchors=[panels_str],
                counterfactual_key="diagnostic_panel_codes",
            ),
        ]
        return ScenarioBundle(
            world=world,
            scenario_family=self.family_name,
            doc_code=world.doc_code,
            title_hint=pt_code,
            facts=facts,
            targets=targets,
            reference_date=world.reference_date.isoformat(),
        )


# Registry of all 14 orthogonal semantic scenario programs
SCENARIO_REGISTRY: dict[str, BaseScenarioProgram] = {
    cls.family_name: cls()
    for cls in (
        CompetingDatesTimelineScenario,
        AmendmentSupersessionScenario,
        MultiEntityAttributionScenario,
        AuthorizationNegationConditionalScenario,
        DistractorMissingnessObservabilityScenario,
        UnitConversionCompetingNumbersScenario,
        TimeScheduleShiftScenario,
        LineItemFinancialAssociationScenario,
        OrderedRepeatedListTrackingScenario,
        NestedObjectDossierScenario,
        EnumPolicyClassificationScenario,
        DurationSlaIntervalsScenario,
        TravelBookingItineraryScenario,
        MedicalIncidentTriageScenario,
    )
}

SCENARIO_FAMILIES: tuple[str, ...] = tuple(SCENARIO_REGISTRY.keys())

SCENARIOS_BY_TYPE: dict[str, tuple[str, ...]] = {
    ftype: tuple(
        name for name, prog in SCENARIO_REGISTRY.items() if ftype in prog.supported_types
    )
    for ftype in ("text", "number", "date", "time", "duration", "boolean", "enum", "list", "object")
}
