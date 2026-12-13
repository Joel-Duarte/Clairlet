"""Forge v2 family 2: Hard temporal extraction (leap years, month-end, relative dates, precedence)."""

from __future__ import annotations

import calendar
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

_EN_MONTHS = calendar.month_name
_PT_MONTHS = [
    "", "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
]


class TemporalHardGenerator(BaseGenerator):
    family_name = "temporal_hard"
    schema_family = "v2_temporal"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        # Force leap years (2024, 2028) and non-leap February/month-end boundaries
        year = rng.choice([2024, 2025, 2026, 2028])
        is_leap = calendar.isleap(year)
        month = rng.choice([1, 2, 3, 4, 6, 9, 11])
        last_dom = calendar.monthrange(year, month)[1]
        ref_date = dt.date(year, month, rng.choice([10, 15, last_dom - 2]))
        grace_days = rng.choice([7, 14, 21, 30, 45])
        deadline_date = ref_date + dt.timedelta(days=grace_days)

        # Superseded vs active milestone date
        old_launch = ref_date + dt.timedelta(days=5)
        new_launch = ref_date + dt.timedelta(days=rng.randint(18, 35))
        month_end = dt.date(year, 2, 29 if is_leap else 28)
        hours = rng.choice([36, 48, 72, 96, 120])
        duration_days = hours // 24

        return {
            "template_variant": f"schedule_{'leap' if is_leap else 'std'}_{rng.randint(0, 2)}",
            "reference_date": ref_date.isoformat(),
            "ref_obj": ref_date,
            "grace_days": grace_days,
            "deadline_date": deadline_date,
            "old_launch": old_launch,
            "new_launch": new_launch,
            "month_end": month_end,
            "hours": hours,
            "duration_days": duration_days,
            "audit_window_unscheduled": rng.random() < 0.25,
            "tz_offset": rng.choice(["UTC-03:00", "UTC+00:00", "UTC+02:00"]),
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        del rng
        ref_d: dt.date = world["ref_obj"]
        old_d: dt.date = world["old_launch"]
        new_d: dt.date = world["new_launch"]
        mend_d: dt.date = world["month_end"]

        if cfg.language == "pt":
            old_str = f"{old_d.day:02d}/{old_d.month:02d}/{old_d.year}"
            new_str = f"{new_d.day} de {_PT_MONTHS[new_d.month]} de {new_d.year}"
            mend_str = f"{mend_d.day} de {_PT_MONTHS[mend_d.month]} de {mend_d.year}"
            audit_line = "Janela de auditoria externa: suspensa sem data marcada." if world["audit_window_unscheduled"] else f"Fechamento contábil de fevereiro: {mend_str}."
            doc = (
                f"CRONOGRAMA OPERACIONAL ({world['tz_offset']})\n"
                f"Regra de precedência: o Comunicado Retificador anula datas anteriores.\n"
                f"Data de referência da emissão: {ref_d.isoformat()}.\n"
                f"Previsão original de lançamento (revogada): {old_str}.\n"
                f"Prazo contratual de carência: {world['grace_days']} dias corridos após a data de referência.\n"
                f"SLA de resposta técnica: {world['hours']} horas corridas (informar em dias).\n"
                f"{audit_line}\n"
                f"Comunicado Retificador: o lançamento oficial ocorrerá em {new_str}."
            )
            fields = {
                "deadline_date": FieldSpec(name="deadline_date", type=FieldType.DATE, instructions="Absolute ISO date after adding grace days to the reference date."),
                "effective_launch_date": FieldSpec(name="effective_launch_date", type=FieldType.DATE, instructions="Superseding official launch date as YYYY-MM-DD."),
                "feb_closing_date": FieldSpec(name="feb_closing_date", type=FieldType.DATE, instructions="February closing ISO date if scheduled, otherwise null."),
                "sla_duration_days": FieldSpec(name="sla_duration_days", type=FieldType.DURATION, unit="days", integer=True, instructions="Response SLA converted into whole days."),
            }
        else:
            old_str = old_d.strftime("%B %d, %Y")
            new_str = f"{new_d.day} {_EN_MONTHS[new_d.month]} {new_d.year}"
            mend_str = mend_d.isoformat()
            audit_line = "February closing review: postponed indefinitely (no date set)." if world["audit_window_unscheduled"] else f"February fiscal closing date: {mend_str}."
            doc = (
                f"OPERATIONAL SCHEDULE NOTICE ({world['tz_offset']})\n"
                f"Precedence clause: Amendment No. 2 overrides any earlier tentative date.\n"
                f"Filing reference date: {ref_d.isoformat()}.\n"
                f"Tentative launch target (superseded): {old_str}.\n"
                f"Cure period: payment is due {world['grace_days']} calendar days after the filing reference date.\n"
                f"Escalation response window: {world['hours']} hours (report duration in days).\n"
                f"{audit_line}\n"
                f"Amendment No. 2: official launch date is {new_str}."
            )
            fields = {
                "deadline_date": FieldSpec(name="deadline_date", type=FieldType.DATE, instructions="Exact payment due date in YYYY-MM-DD computed from reference date plus cure days."),
                "effective_launch_date": FieldSpec(name="effective_launch_date", type=FieldType.DATE, instructions="Active official launch date under Amendment No. 2 in YYYY-MM-DD."),
                "feb_closing_date": FieldSpec(name="feb_closing_date", type=FieldType.DATE, instructions="Scheduled February fiscal closing date in YYYY-MM-DD, or null if postponed indefinitely."),
                "sla_duration_days": FieldSpec(name="sla_duration_days", type=FieldType.DURATION, unit="days", integer=True, instructions="Escalation window converted to whole days."),
            }
        return doc, fields, [new_str, ref_d.isoformat(), str(world["grace_days"]), str(world["hours"])]

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        del fields, cfg
        labels: dict[str, FieldLabel] = {
            "deadline_date": FieldLabel(
                value=world["deadline_date"].isoformat(),
                normalized_value=world["deadline_date"].isoformat(),
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="TemporalHardSolver",
            ),
            "effective_launch_date": FieldLabel(
                value=world["new_launch"].isoformat(),
                normalized_value=world["new_launch"].isoformat(),
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="TemporalHardSolver",
            ),
            "sla_duration_days": FieldLabel(
                value=int(world["duration_days"]),
                normalized_value=str(world["duration_days"]),
                status=ValueStatus.PRESENT,
                unit="days",
                evidence_spans=find_all_spans(doc_text, str(world["hours"])),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="TemporalHardSolver",
            ),
        }
        if world["audit_window_unscheduled"]:
            labels["feb_closing_date"] = FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.MISSING,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="TemporalHardSolver",
            )
        else:
            labels["feb_closing_date"] = FieldLabel(
                value=world["month_end"].isoformat(),
                normalized_value=world["month_end"].isoformat(),
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="TemporalHardSolver",
            )
        return labels
