"""Forge v2 family 6: Unseen schemas, paraphrased instructions, long distractor prose, and mixed types."""

from __future__ import annotations

import datetime as dt
import random
from typing import Any

from clairlet.generators.base import BaseGenerator, GeneratorConfig, find_all_spans
from clairlet.schemas.canonical import (
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)

_FILLER_CLAUSES_EN = [
    "Standard operating procedure section 14 governs archival storage intervals and backup verification.",
    "Routine facility telemetry logged normal ambient humidity across warehouse bays A through D.",
    "Quarterly vendor onboarding questionnaires must remain on file with corporate compliance.",
    "Historical maintenance tickets from prior fiscal years are excluded from current quarterly reconciliation.",
]
_FILLER_CLAUSES_PT = [
    "A seção 14 do manual operacional regulamenta prazos de arquivamento e conferência documental.",
    "Os sensores ambientais dos galpões A a D registraram operação regular durante o turno noturno.",
    "Questionários cadastrais anuais permanecem sob guarda do departamento de conformidade.",
    "Chamados encerrados em exercícios anteriores não compõem a conciliação vigente.",
]


class GeneralizationHardGenerator(BaseGenerator):
    family_name = "generalization_hard"
    schema_family = "v2_generalization"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        del cfg
        domain = rng.choice(["clinical_trial", "security_incident", "port_customs"])
        sev = rng.choice(["low", "moderate", "critical"])
        site_code = f"{rng.choice(['LIS', 'SAO', 'NYC', 'BER', 'SGP'])}-{rng.randint(100, 999)}"
        event_date = dt.date(rng.randint(2024, 2027), rng.randint(1, 12), rng.randint(1, 28))
        cutoff_time = f"{rng.randint(8, 19):02d}:{rng.choice(['00', '15', '30', '45'])}"
        requires_followup = rng.choice([True, False])
        cases_count = rng.randint(3, 85)
        n_fillers = rng.randint(4, 9)
        return {
            "template_variant": f"{domain}_{sev}_{n_fillers}",
            "domain": domain,
            "severity": sev,
            "site_code": site_code,
            "event_date": event_date.isoformat(),
            "cutoff_time": cutoff_time,
            "requires_followup": requires_followup,
            "cases_count": cases_count,
            "n_fillers": n_fillers,
            "optional_note": f"Protocol-{rng.randint(10, 99)}" if rng.random() < 0.55 else None,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        fillers = rng.choices(_FILLER_CLAUSES_PT if cfg.language == "pt" else _FILLER_CLAUSES_EN, k=world["n_fillers"])
        filler_block = "\n".join(fillers)
        note_line_en = f"Supplementary protocol tag: {world['optional_note']}." if world["optional_note"] else "Supplementary protocol tag: none assigned."
        note_line_pt = f"Etiqueta complementar de protocolo: {world['optional_note']}." if world["optional_note"] else "Etiqueta complementar de protocolo: nenhuma atribuída."

        if cfg.language == "pt":
            doc = (
                f"RELATÓRIO DE CAMPO [{world['domain'].upper()}]\n"
                f"{filler_block[:len(filler_block)//2]}\n"
                f"Estação emissora responsável: {world['site_code']}.\n"
                f"Data consolidada do evento: {world['event_date']} às {world['cutoff_time']}.\n"
                f"Classificação de criticidade: {world['severity']}.\n"
                f"Contagem verificada de ocorrências ativas: {world['cases_count']}.\n"
                f"Exige acompanhamento imediato: {'sim' if world['requires_followup'] else 'não'}.\n"
                f"{note_line_pt}\n"
                f"{filler_block[len(filler_block)//2:]}"
            )
            fields = {
                "station_identifier": FieldSpec(name="station_identifier", type=FieldType.TEXT, instructions="Paraphrased: copy the reporting station code."),
                "consolidated_date": FieldSpec(name="consolidated_date", type=FieldType.DATE, instructions="Event date in YYYY-MM-DD format."),
                "event_time": FieldSpec(name="event_time", type=FieldType.TIME, instructions="24-hour clock time HH:MM."),
                "severity_tier": FieldSpec(name="severity_tier", type=FieldType.ENUM, enum=["low", "moderate", "critical"], instructions="Assigned severity tier."),
                "active_case_count": FieldSpec(name="active_case_count", type=FieldType.NUMBER, integer=True, instructions="Integer count of active incidents."),
                "needs_followup": FieldSpec(name="needs_followup", type=FieldType.BOOLEAN, instructions="True if immediate follow-up is required."),
                "protocol_tag": FieldSpec(name="protocol_tag", type=FieldType.TEXT, instructions="Supplementary protocol identifier if present, else null."),
            }
        else:
            doc = (
                f"FIELD DISPATCH [{world['domain'].upper()}]\n"
                f"{filler_block[:len(filler_block)//2]}\n"
                f"Primary reporting facility code: {world['site_code']}.\n"
                f"Verified incident timestamp: {world['event_date']} at {world['cutoff_time']}.\n"
                f"Designated severity classification: {world['severity']}.\n"
                f"Confirmed active case count: {world['cases_count']}.\n"
                f"Immediate remediation follow-up mandated: {'yes' if world['requires_followup'] else 'no'}.\n"
                f"{note_line_en}\n"
                f"{filler_block[len(filler_block)//2:]}"
            )
            fields = {
                "station_identifier": FieldSpec(name="station_identifier", type=FieldType.TEXT, instructions="Extract the primary reporting facility identifier."),
                "consolidated_date": FieldSpec(name="consolidated_date", type=FieldType.DATE, instructions="Incident date in YYYY-MM-DD format."),
                "event_time": FieldSpec(name="event_time", type=FieldType.TIME, instructions="Local incident time in 24h HH:MM."),
                "severity_tier": FieldSpec(name="severity_tier", type=FieldType.ENUM, enum=["low", "moderate", "critical"], instructions="Classify severity from allowed options."),
                "active_case_count": FieldSpec(name="active_case_count", type=FieldType.NUMBER, integer=True, instructions="Exact integer number of active cases."),
                "needs_followup": FieldSpec(name="needs_followup", type=FieldType.BOOLEAN, instructions="Boolean indicating whether follow-up is mandated."),
                "protocol_tag": FieldSpec(name="protocol_tag", type=FieldType.TEXT, instructions="Optional protocol tag if assigned, else null."),
            }
        protected = [world["site_code"], world["event_date"], world["cutoff_time"], str(world["cases_count"])]
        if world["optional_note"]:
            protected.append(world["optional_note"])
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        del fields, cfg
        labels: dict[str, FieldLabel] = {
            "station_identifier": FieldLabel(
                value=world["site_code"],
                normalized_value=world["site_code"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["site_code"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            ),
            "consolidated_date": FieldLabel(
                value=world["event_date"],
                normalized_value=world["event_date"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["event_date"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            ),
            "event_time": FieldLabel(
                value=world["cutoff_time"],
                normalized_value=world["cutoff_time"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["cutoff_time"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            ),
            "severity_tier": FieldLabel(
                value=world["severity"],
                normalized_value=world["severity"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["severity"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            ),
            "active_case_count": FieldLabel(
                value=int(world["cases_count"]),
                normalized_value=str(world["cases_count"]),
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, str(world["cases_count"])),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            ),
            "needs_followup": FieldLabel(
                value=bool(world["requires_followup"]),
                normalized_value=bool(world["requires_followup"]),
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            ),
        }
        if world["optional_note"]:
            labels["protocol_tag"] = FieldLabel(
                value=world["optional_note"],
                normalized_value=world["optional_note"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["optional_note"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            )
        else:
            labels["protocol_tag"] = FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.MISSING,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="GeneralizationHardSolver",
            )
        return labels
